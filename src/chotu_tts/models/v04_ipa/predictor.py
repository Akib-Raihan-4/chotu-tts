"""Chotu-TTS v0.4 predictor (native 80 Hz, direct per-voice conditioning).

Differences from v0.3:
  * no ``dec_spk_proj`` / ``dec_film`` modules - the decoder projection and
    FiLM scales/shifts are stored per voice in the voice file;
  * attention sink K/V are per voice (one sink per loop) instead of shared
    learned parameters;
  * ``voice_table`` rows are full flat voice vectors (see ``voice_layout``).

Layout:
  phoneme ids -> embedding + encoder voice slice -> 4-loop encoder
              -> duration head -> frame expansion (phoneme -> 80 Hz frames)
              -> decoder input projection + stored speaker bias / FiLM
              -> 4-loop decoder -> lf0 / voicing / mcep / bap / latent / energy
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .voice_layout import VoiceLayout

N_POS_FEAT = 6  # frac, frac^2, pos_start, pos_end, log_dur, stream_pos


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


def exclusive_self_attention_proj(y: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """XSA: remove the self-value direction from the attention output."""
    s = torch.linalg.norm(v, dim=-1, keepdim=True) + 1e-6
    return y - ((y * v).sum(dim=-1, keepdim=True) / (s * s)) * v


class SwiGLUFFN(nn.Module):
    def __init__(self, dim: int, ffn_mult: int = 2) -> None:
        super().__init__()
        self.hidden_dim = int(dim * ffn_mult)
        self.w_gate_up = nn.Linear(dim, 2 * self.hidden_dim, bias=True)
        self.w_down = nn.Linear(self.hidden_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = self.w_gate_up(x)
        gate, up = gate_up.chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


class ConformerConvModule(nn.Module):
    """Conformer convolution sub-block (GLU -> depthwise conv -> BN -> SiLU)."""

    def __init__(self, dim: int, kernel_size: int = 15) -> None:
        super().__init__()
        self.pw1 = nn.Conv1d(dim, 2 * dim, kernel_size=1)
        self.dw = nn.Conv1d(
            dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim
        )
        self.bn = nn.BatchNorm1d(dim)
        self.act = nn.SiLU()
        self.pw2 = nn.Conv1d(dim, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.transpose(1, 2)
        h = F.glu(self.pw1(h), dim=1)
        h = self.dw(h)
        h = self.act(self.bn(h))
        return self.pw2(h).transpose(1, 2)


class ConformerBlock(nn.Module):
    """Macaron FFN -> self-attention -> convolution -> FFN -> LayerNorm."""

    def __init__(self, dim: int, heads: int, kernel_size: int = 15, ffn_mult: int = 2) -> None:
        super().__init__()
        assert dim % heads == 0
        self.heads = int(heads)
        self.head_dim = dim // heads
        self.norm_ff1 = nn.LayerNorm(dim)
        self.ff1 = SwiGLUFFN(dim, ffn_mult)
        self.norm_attn = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out_proj = nn.Linear(dim, dim)
        self.norm_conv = nn.LayerNorm(dim)
        self.conv = ConformerConvModule(dim, kernel_size)
        self.norm_ff2 = nn.LayerNorm(dim)
        self.ff2 = SwiGLUFFN(dim, ffn_mult)
        self.norm_out = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + 0.5 * self.ff1(self.norm_ff1(x))

        h = self.norm_attn(x)
        bsz, seq, _ = h.shape
        q, k, v = self.qkv(h).view(bsz, seq, 3, self.heads, self.head_dim).unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn_mask = None if mask is None else mask.unsqueeze(1).unsqueeze(2).to(torch.bool)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        a = a.transpose(1, 2).reshape(bsz, seq, -1)
        x = x + self.out_proj(a)

        x = x + self.conv(self.norm_conv(x))
        x = x + 0.5 * self.ff2(self.norm_ff2(x))
        return self.norm_out(x)


class ConformerDurationHead(nn.Module):
    """Per-phoneme duration predictor: Conformer stack over encoder states."""

    def __init__(
        self, dim: int, heads: int = 4, layers: int = 2, kernel_size: int = 15, ffn_mult: int = 2
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [ConformerBlock(dim, heads, kernel_size, ffn_mult) for _ in range(layers)]
        )
        self.out = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x, mask=mask)
        return self.out(x).squeeze(-1)


class LoopedXSASWABlockV04(nn.Module):
    """Weight-tied K-loop XSA-SWA block with per-voice pinned NoPE sinks.

    ``sink_k`` / ``sink_v`` are supplied by the caller with shape
    ``[bsz, num_loops, num_heads, num_sinks, head_dim]``.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_loops: int = 4,
        window: int = 60,
        lookahead: int = 2,
        num_sinks: int = 1,
        ffn_mult: int = 2,
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0
        head_dim = dim // num_heads
        assert head_dim % 2 == 0

        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.num_loops = int(num_loops)
        self.window = int(window)
        self.lookahead = int(lookahead)
        self.num_sinks = int(num_sinks)
        self.total_window = self.num_sinks + self.window + self.lookahead
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.loop_emb = nn.Parameter(torch.zeros(self.num_loops, 1, 1, self.dim))

        self.norm1 = nn.LayerNorm(self.dim)
        self.qkv = nn.Linear(self.dim, 3 * self.dim, bias=True)
        self.out_proj = nn.Linear(self.dim, self.dim, bias=True)
        self.norm2 = nn.LayerNorm(self.dim)
        self.ffn = SwiGLUFFN(self.dim, ffn_mult=ffn_mult)

        inv_freq = 1.0 / (
            rope_base ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._attn_bias_cache: dict[tuple[Any, ...], tuple[torch.Tensor, ...]] = {}
        self._step_const_cache: dict[tuple[torch.dtype, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_step_consts(self, dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        key = (dtype, device)
        pair = self._step_const_cache.get(key)
        if pair is None:
            pair = (
                torch.tensor(-1e9, device=device, dtype=dtype),
                torch.tensor(0.0, device=device, dtype=dtype),
            )
            self._step_const_cache[key] = pair
        return pair

    def _get_block_biases(
        self, seq_len: int, block_q: int, dtype: torch.dtype, device: torch.device
    ) -> tuple[torch.Tensor, ...]:
        key = (seq_len, block_q, self.window, self.lookahead, self.num_sinks, dtype, device)
        cached = self._attn_bias_cache.get(key)
        if cached is not None:
            return cached
        neg_inf, zero = self._get_step_consts(dtype, device)
        biases: list[torch.Tensor] = []
        for q0 in range(0, seq_len, block_q):
            q1 = min(seq_len, q0 + block_q)
            k0 = max(0, q0 - self.window + 1)
            k1 = min(seq_len, q1 + self.lookahead)
            q_pos = torch.arange(q0, q1, device=device, dtype=torch.int64).unsqueeze(1)
            k_pos = torch.arange(k0, k1, device=device, dtype=torch.int64).unsqueeze(0)
            win_valid = (k_pos >= (q_pos - self.window + 1)) & (k_pos <= (q_pos + self.lookahead))
            sink_valid = torch.ones((q1 - q0, self.num_sinks), device=device, dtype=torch.bool)
            valid = torch.cat((sink_valid, win_valid), dim=1).unsqueeze(0).unsqueeze(0)
            biases.append(torch.where(valid, zero, neg_inf))
        result = tuple(biases)
        if len(self._attn_bias_cache) >= 32:
            self._attn_bias_cache.clear()
        self._attn_bias_cache[key] = result
        return result

    def _rope_cos_sin(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = positions.to(dtype=self.inv_freq.dtype).unsqueeze(-1) * self.inv_freq.unsqueeze(0)
        return torch.cos(freqs).unsqueeze(0).unsqueeze(0), torch.sin(freqs).unsqueeze(0).unsqueeze(0)

    @staticmethod
    def _film(h: torch.Tensor, loop_idx: int, film: torch.Tensor | None) -> torch.Tensor:
        if film is None:
            return h
        scale = film[:, loop_idx, 0].unsqueeze(1)
        shift = film[:, loop_idx, 1].unsqueeze(1)
        return h * (1.0 + scale) + shift

    def forward(
        self,
        x: torch.Tensor,
        sink_k: torch.Tensor,
        sink_v: torch.Tensor,
        mask: torch.Tensor | None = None,
        film: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        device = x.device
        pos = torch.arange(seq_len, device=device, dtype=torch.int64)
        cos, sin = self._rope_cos_sin(pos)

        block_q = 64 if seq_len <= 256 else 128
        neg_inf, zero = self._get_step_consts(x.dtype, device)
        block_biases = self._get_block_biases(seq_len, block_q, x.dtype, device)
        if mask is None:
            key_pad_full = None
            sink_pad = None
        else:
            key_pad_full = mask.to(dtype=torch.bool)
            sink_pad = torch.ones((bsz, 1, 1, self.num_sinks), device=device, dtype=torch.bool)

        h = x
        for loop_idx in range(self.num_loops):
            h_in = self._film(self.norm1(h + self.loop_emb[loop_idx]), loop_idx, film)

            qkv = self.qkv(h_in).view(bsz, seq_len, 3, self.num_heads, self.head_dim)
            q = apply_rope(qkv[:, :, 0].transpose(1, 2), cos, sin)
            k = apply_rope(qkv[:, :, 1].transpose(1, 2), cos, sin)
            v = qkv[:, :, 2].transpose(1, 2)

            sk = sink_k[:, loop_idx]
            sv = sink_v[:, loop_idx]

            if seq_len <= block_q:
                k_full = torch.cat((sk, k), dim=2)
                v_full = torch.cat((sv, v), dim=2)
                attn_bias = block_biases[0]
                if key_pad_full is not None:
                    pad_valid = torch.cat((sink_pad, key_pad_full.unsqueeze(1).unsqueeze(2)), dim=-1)
                    attn_bias = torch.where(pad_valid, attn_bias, neg_inf)
                scores = torch.matmul(q, k_full.transpose(-2, -1)) * self.scale
                attn = torch.softmax(scores + attn_bias, dim=-1)
                y = torch.matmul(attn, v_full)
            else:
                y_chunks: list[torch.Tensor] = []
                for bi, q0 in enumerate(range(0, seq_len, block_q)):
                    q1 = min(seq_len, q0 + block_q)
                    k0 = max(0, q0 - self.window + 1)
                    k1 = min(seq_len, q1 + self.lookahead)
                    k_full = torch.cat((sk, k[:, :, k0:k1, :]), dim=2)
                    v_full = torch.cat((sv, v[:, :, k0:k1, :]), dim=2)
                    attn_bias = block_biases[bi]
                    if key_pad_full is not None:
                        pad_valid = torch.cat(
                            (sink_pad, key_pad_full[:, k0:k1].unsqueeze(1).unsqueeze(2)), dim=-1
                        )
                        attn_bias = torch.where(pad_valid, attn_bias, neg_inf)
                    scores = torch.matmul(q[:, :, q0:q1, :], k_full.transpose(-2, -1)) * self.scale
                    attn = torch.softmax(scores + attn_bias, dim=-1)
                    y_chunks.append(torch.matmul(attn, v_full))
                y = torch.cat(y_chunks, dim=2)

            z = exclusive_self_attention_proj(y, v)
            z = z.transpose(1, 2).contiguous().view(bsz, seq_len, self.dim)
            h = h + self.out_proj(z)
            h = h + self.ffn(self.norm2(h))
            if mask is not None:
                h = h * mask.unsqueeze(-1)
        return h

    def forward_step(
        self,
        x_chunk: torch.Tensor,
        kv_cache: torch.Tensor,
        pos_offset: torch.Tensor,
        commit_len: torch.Tensor,
        sink_k: torch.Tensor,
        sink_v: torch.Tensor,
        film: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact streaming step. ``kv_cache`` is [loops, 2, B, heads, window, head_dim]."""
        bsz, chunk_len, _ = x_chunk.shape
        device = x_chunk.device

        pos_off_t = pos_offset.reshape(1).to(device=device, dtype=torch.int64)
        c_len_t = commit_len.reshape(1).to(device=device, dtype=torch.int64)
        c_end = int(c_len_t[0])

        chunk_pos = pos_off_t + torch.arange(chunk_len, device=device, dtype=torch.int64)
        cache_pos = pos_off_t - self.window + torch.arange(self.window, device=device, dtype=torch.int64)
        cos, sin = self._rope_cos_sin(chunk_pos)

        q_pos = chunk_pos.unsqueeze(1)
        k_cache_pos = cache_pos.unsqueeze(0)
        k_chunk_pos = chunk_pos.unsqueeze(0)

        sink_valid = torch.ones((chunk_len, self.num_sinks), device=device, dtype=torch.bool)
        cache_valid = (
            (k_cache_pos >= 0)
            & (k_cache_pos >= (q_pos - self.window + 1))
            & (k_cache_pos <= (q_pos + self.lookahead))
        )
        chunk_valid = (
            (k_chunk_pos >= (q_pos - self.window + 1))
            & (k_chunk_pos <= (q_pos + self.lookahead))
        )
        valid = torch.cat((sink_valid, cache_valid, chunk_valid), dim=1).unsqueeze(0).unsqueeze(0)

        neg_inf, zero = self._get_step_consts(x_chunk.dtype, device)
        attn_bias = torch.where(valid, zero, neg_inf)

        h = x_chunk
        new_cache_layers: list[torch.Tensor] = []

        for loop_idx in range(self.num_loops):
            h_in = self._film(self.norm1(h + self.loop_emb[loop_idx]), loop_idx, film)

            qkv = self.qkv(h_in).view(bsz, chunk_len, 3, self.num_heads, self.head_dim)
            q = apply_rope(qkv[:, :, 0].transpose(1, 2), cos, sin)
            k = apply_rope(qkv[:, :, 1].transpose(1, 2), cos, sin)
            v = qkv[:, :, 2].transpose(1, 2)

            k_cache = kv_cache[loop_idx, 0]
            v_cache = kv_cache[loop_idx, 1]
            sk = sink_k[:, loop_idx]
            sv = sink_v[:, loop_idx]

            k_full = torch.cat((sk, k_cache, k), dim=2)
            v_full = torch.cat((sv, v_cache, v), dim=2)

            scores = torch.matmul(q, k_full.transpose(-2, -1)) * self.scale
            attn = torch.softmax(scores + attn_bias, dim=-1)
            y = torch.matmul(attn, v_full)

            z = exclusive_self_attention_proj(y, v)
            z = z.transpose(1, 2).contiguous().view(bsz, chunk_len, self.dim)
            h = h + self.out_proj(z)
            h = h + self.ffn(self.norm2(h))

            if c_end == 0:
                k_new, v_new = k_cache, v_cache
            elif c_end >= self.window:
                k_new = k[:, :, c_end - self.window : c_end, :]
                v_new = v[:, :, c_end - self.window : c_end, :]
            else:
                k_new = torch.cat((k_cache[:, :, c_end:, :], k[:, :, :c_end, :]), dim=2)
                v_new = torch.cat((v_cache[:, :, c_end:, :], v[:, :, :c_end, :]), dim=2)
            new_cache_layers.append(torch.stack((k_new, v_new), dim=0))

        return h, torch.stack(new_cache_layers, dim=0), pos_off_t + c_len_t


class ChotuV04Predictor(nn.Module):
    """Chotu v0.4 predictor: direct per-voice values, per-voice sinks."""

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        super().__init__()
        c = cfg or {}
        self.vocab_size = int(c.get("vocab_size", 192))
        self.pad_id = int(c.get("pad_id", self.vocab_size - 1))
        self.num_speakers = int(c.get("num_speakers", 8))
        self.enc_dim = int(c.get("enc_dim", 96))
        self.enc_heads = int(c.get("enc_heads", 4))
        self.enc_loops = int(c.get("enc_loops", 4))
        self.enc_sinks = int(c.get("enc_sinks", 1))
        self.enc_window = int(c.get("enc_window", 60))
        self.enc_lookahead = int(c.get("enc_lookahead", 2))
        self.dec_dim = int(c.get("dec_dim", 160))
        self.dec_heads = int(c.get("dec_heads", 4))
        self.dec_loops = int(c.get("dec_loops", 4))
        self.dec_sinks = int(c.get("dec_sinks", 1))
        self.dec_window = int(c.get("dec_window", 122))
        self.dec_lookahead = int(c.get("dec_lookahead", 4))
        self.n_mcep = int(c.get("n_mcep", 48))
        self.n_bap = int(c.get("n_bap", 5))
        self.n_latent = int(c.get("n_latent", 32))
        self.n_stress = int(c.get("n_stress", 8))
        self.n_tone = int(c.get("n_tone", 6))
        self.vocoder_cfg = dict(c.get("vocoder", {}))
        self.layout = VoiceLayout.from_config(c, self.vocoder_cfg)

        self.emb = nn.Embedding(self.vocab_size, self.enc_dim)
        self.stress_emb = nn.Embedding(self.n_stress, self.enc_dim)
        self.tone_emb = nn.Embedding(self.n_tone, self.enc_dim)
        self.voice_table = nn.Parameter(torch.randn(self.num_speakers, self.layout.total) * 0.05)

        self.encoder = LoopedXSASWABlockV04(
            self.enc_dim,
            self.enc_heads,
            self.enc_loops,
            window=self.enc_window,
            lookahead=self.enc_lookahead,
            num_sinks=self.enc_sinks,
        )
        self.dur_head = None
        self.dur_arch = str(c.get("dur_arch", "conformer"))
        if self.dur_arch == "conformer":
            self.dur_heads = int(c.get("dur_heads", 4))
            self.dur_layers = int(c.get("dur_layers", 2))
            self.dur_conv_kernel = int(c.get("dur_conv_kernel", 15))
            self.dur_head = ConformerDurationHead(
                self.enc_dim,
                heads=self.dur_heads,
                layers=self.dur_layers,
                kernel_size=self.dur_conv_kernel,
            )
        else:
            self.dur_head = nn.Sequential(
                nn.Linear(self.enc_dim, 32),
                nn.SiLU(),
                nn.Linear(32, 1),
            )

        self.dec_in = nn.Linear(self.enc_dim + N_POS_FEAT, self.dec_dim)
        self.decoder = LoopedXSASWABlockV04(
            self.dec_dim,
            self.dec_heads,
            self.dec_loops,
            window=self.dec_window,
            lookahead=self.dec_lookahead,
            num_sinks=self.dec_sinks,
        )
        # lf0 + voicing + mcep + bap + latent + energy
        self.out_dim = 2 + self.n_mcep + self.n_bap + self.n_latent + 1
        self.out_head = nn.Linear(self.dec_dim, self.out_dim)

        self.register_buffer("lf0_mean", torch.tensor(5.0, dtype=torch.float32))
        self.register_buffer("lf0_std", torch.tensor(0.35, dtype=torch.float32))
        self.register_buffer("mcep_mean", torch.zeros(self.n_mcep, dtype=torch.float32))
        self.register_buffer("mcep_std", torch.ones(self.n_mcep, dtype=torch.float32))

        # Per-loop sinks, reshaped from the flat voice vector.
        self._enc_sink_shape = (self.enc_loops, self.enc_heads, self.enc_sinks, self.enc_dim // self.enc_heads)
        self._dec_sink_shape = (self.dec_loops, self.dec_heads, self.dec_sinks, self.dec_dim // self.dec_heads)

    def config(self) -> dict[str, Any]:
        return {
            "vocab_size": self.vocab_size,
            "pad_id": self.pad_id,
            "num_speakers": self.num_speakers,
            "enc_dim": self.enc_dim,
            "enc_heads": self.enc_heads,
            "enc_loops": self.enc_loops,
            "enc_sinks": self.enc_sinks,
            "enc_window": self.enc_window,
            "enc_lookahead": self.enc_lookahead,
            "dec_dim": self.dec_dim,
            "dec_heads": self.dec_heads,
            "dec_loops": self.dec_loops,
            "dec_sinks": self.dec_sinks,
            "dec_window": self.dec_window,
            "dec_lookahead": self.dec_lookahead,
            "n_mcep": self.n_mcep,
            "n_bap": self.n_bap,
            "n_latent": self.n_latent,
            "n_stress": self.n_stress,
            "n_tone": self.n_tone,
            "dur_arch": self.dur_arch,
            "voice_floats": self.layout.total,
            "frame_rate_hz": 80,
        }

    # -- voice helpers -----------------------------------------------------
    def get_voice(self, speaker_id: torch.Tensor) -> torch.Tensor:
        return self.voice_table[speaker_id.reshape(-1)]

    def _as_batched(self, voice_vec: torch.Tensor) -> torch.Tensor:
        return voice_vec.unsqueeze(0) if voice_vec.dim() == 1 else voice_vec

    def split_voice(self, voice_vec: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.layout.unpack(self._as_batched(voice_vec))

    def _enc_sinks(self, parts: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = parts["sink_k"].shape[0]
        sk = parts["sink_k"][..., : self.enc_loops * self.enc_dim].reshape(bsz, *self._enc_sink_shape)
        sv = parts["sink_v"][..., : self.enc_loops * self.enc_dim].reshape(bsz, *self._enc_sink_shape)
        return sk, sv

    def _dec_sinks(self, parts: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = parts["sink_k"].shape[0]
        off = self.enc_loops * self.enc_dim
        sk = parts["sink_k"][..., off:].reshape(bsz, *self._dec_sink_shape)
        sv = parts["sink_v"][..., off:].reshape(bsz, *self._dec_sink_shape)
        return sk, sv

    # -- inference ---------------------------------------------------------
    def encode_phonemes(
        self,
        ids: torch.Tensor,
        speaker_id: torch.Tensor,
        p_mask: torch.Tensor | None = None,
        stress: torch.Tensor | None = None,
        tone: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        parts = self.split_voice(self.get_voice(speaker_id))
        return self.encode_phonemes_voice(
            ids,
            parts["enc_spk"],
            p_mask=p_mask,
            enc_sink_k=parts["sink_k"],
            enc_sink_v=parts["sink_v"],
            enc_film=parts["enc_film"],
            stress=stress,
            tone=tone,
        )

    def encode_phonemes_voice(
        self,
        ids: torch.Tensor,
        enc_spk: torch.Tensor,
        p_mask: torch.Tensor | None = None,
        enc_sink_k: torch.Tensor | None = None,
        enc_sink_v: torch.Tensor | None = None,
        enc_film: torch.Tensor | None = None,
        stress: torch.Tensor | None = None,
        tone: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = ids.shape[0]
        if enc_sink_k is None:
            enc_sink_k = torch.zeros(bsz, self.enc_loops * self.enc_dim, device=ids.device, dtype=enc_spk.dtype)
        if enc_sink_v is None:
            enc_sink_v = torch.zeros(bsz, self.enc_loops * self.enc_dim, device=ids.device, dtype=enc_spk.dtype)
        sk = enc_sink_k[..., : self.enc_loops * self.enc_dim].reshape(bsz, *self._enc_sink_shape)
        sv = enc_sink_v[..., : self.enc_loops * self.enc_dim].reshape(bsz, *self._enc_sink_shape)
        film = None
        if enc_film is not None:
            film = enc_film.view(bsz, self.enc_loops, 2, self.enc_dim)
        x = self.emb(ids) + enc_spk.unsqueeze(1)
        if stress is not None:
            x = x + self.stress_emb(stress)
        if tone is not None:
            x = x + self.tone_emb(tone)
        if p_mask is not None:
            x = x * p_mask.unsqueeze(-1)
        enc = self.encoder(x, sink_k=sk, sink_v=sv, mask=p_mask, film=film)
        if self.dur_arch == "conformer":
            log_dur = self.dur_head(enc, mask=p_mask)
        else:
            log_dur = self.dur_head(enc).squeeze(-1)
        return enc, log_dur

    @staticmethod
    def build_expansion_single(
        enc_1: torch.Tensor, durs_1: torch.Tensor, frame_offset: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Expand [1, P, C] by integer 80 Hz durations [P]."""
        durs_i = torch.clamp(durs_1.long(), min=1)
        t_len = int(durs_i.sum().item())
        device = enc_1.device
        idx = torch.repeat_interleave(torch.arange(durs_i.shape[0], device=device), durs_i)
        exp_enc = enc_1[:, idx, :]
        starts = torch.cumsum(durs_i, dim=0) - durs_i
        j_within = torch.arange(t_len, device=device, dtype=torch.float32) - starts[idx].float()
        dur_f = durs_i[idx].float()
        frac = torch.where(
            dur_f > 1.0, j_within / torch.clamp(dur_f - 1.0, min=1.0), torch.full_like(dur_f, 0.5)
        )
        pos_start = torch.clamp(j_within, max=10.0) / 10.0
        pos_end = torch.clamp(dur_f - 1.0 - j_within, max=10.0) / 10.0
        log_dur = torch.log(dur_f)
        t_abs = torch.arange(t_len, device=device, dtype=torch.float32) + float(frame_offset)
        stream_pos = torch.tanh(t_abs / 300.0)
        pos_feats = torch.stack(
            [frac, frac * frac, pos_start, pos_end, log_dur, stream_pos], dim=-1
        ).unsqueeze(0)
        return exp_enc, pos_feats

    def _decoder_hidden(
        self, exp_enc: torch.Tensor, pos_feats: torch.Tensor, dec_proj: torch.Tensor
    ) -> torch.Tensor:
        return self.dec_in(torch.cat([exp_enc, pos_feats], dim=-1)) + dec_proj.unsqueeze(1)

    def _split_outputs(
        self, out: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        lf0 = torch.clamp(out[:, :, 0] * self.lf0_std + self.lf0_mean, 3.85, 6.2)
        voi = torch.sigmoid(out[:, :, 1])
        mcep = out[:, :, 2 : 2 + self.n_mcep] * self.mcep_std + self.mcep_mean
        bap = 0.03 + 0.97 * torch.sigmoid(
            out[:, :, 2 + self.n_mcep : 2 + self.n_mcep + self.n_bap]
        )
        lat_s = 2 + self.n_mcep + self.n_bap
        lat = out[:, :, lat_s : lat_s + self.n_latent]
        energy = out[:, :, -1]
        return lf0, voi, mcep, bap, lat, energy

    def decode_frames(
        self,
        exp_enc: torch.Tensor,
        pos_feats: torch.Tensor,
        speaker_id: torch.Tensor,
        f_mask: torch.Tensor | None = None,
    ):
        parts = self.split_voice(self.get_voice(speaker_id))
        sink_k, sink_v = self._dec_sinks(parts)
        return self.decode_frames_voice(
            exp_enc,
            pos_feats,
            parts["dec_proj"],
            parts["dec_film"].view(-1, self.dec_loops, 2, self.dec_dim),
            sink_k,
            sink_v,
            f_mask=f_mask,
        )

    def decode_frames_voice(
        self,
        exp_enc: torch.Tensor,
        pos_feats: torch.Tensor,
        dec_proj: torch.Tensor,
        dec_film: torch.Tensor,
        sink_k: torch.Tensor,
        sink_v: torch.Tensor,
        f_mask: torch.Tensor | None = None,
    ):
        h = self._decoder_hidden(exp_enc, pos_feats, dec_proj)
        if f_mask is not None:
            h = h * f_mask.unsqueeze(-1)
        h = self.decoder(h, sink_k=sink_k, sink_v=sink_v, mask=f_mask, film=dec_film)
        return self._split_outputs(self.out_head(h))

    def infer_single(
        self,
        phoneme_ids_1: torch.Tensor,
        speaker_id_1: torch.Tensor,
        stress: torch.Tensor | None = None,
        tone: torch.Tensor | None = None,
    ):
        return self.infer_from_voice(
            phoneme_ids_1, self.get_voice(speaker_id_1), stress=stress, tone=tone
        )

    def infer_from_voice(
        self,
        phoneme_ids_1: torch.Tensor,
        voice_vec: torch.Tensor,
        stress: torch.Tensor | None = None,
        tone: torch.Tensor | None = None,
    ):
        parts = self.split_voice(voice_vec)
        dec_sk, dec_sv = self._dec_sinks(parts)
        enc, log_dur = self.encode_phonemes_voice(
            phoneme_ids_1,
            parts["enc_spk"],
            p_mask=None,
            enc_sink_k=parts["sink_k"],
            enc_sink_v=parts["sink_v"],
            enc_film=parts["enc_film"],
            stress=stress,
            tone=tone,
        )
        durs = torch.clamp(torch.round(torch.exp(torch.clamp(log_dur[0], 0.0, 4.5))), min=1.0).long()
        exp_enc, pos_feats = self.build_expansion_single(enc, durs)
        lf0, voi, mcep, bap, lat, energy = self.decode_frames_voice(
            exp_enc,
            pos_feats,
            parts["dec_proj"],
            parts["dec_film"].view(-1, self.dec_loops, 2, self.dec_dim),
            dec_sk,
            dec_sv,
            f_mask=None,
        )
        return durs, lf0, voi, mcep, bap, lat, energy
