"""Standalone ONNX export for Chotu-TTS v0.4 (predictor + optional vocoder + voices).

Exports:
  - ``encoder_v04.onnx``:
      inputs:  (ids [B,P], stress [B,P], tone [B,P], p_mask [B,P], voice_vec [B,V])
      outputs: (enc [B,P,enc_dim], log_dur [B,P])
  - ``decoder_v04.onnx``:
      inputs:  (exp_enc [B,T,enc_dim], pos [B,T,6], f_mask [B,T], voice_vec [B,V])
      outputs: (lf0 [B,T], voi [B,T], mcep [B,T,n_mcep], bap [B,T,n_bap],
                latent [B,T,n_latent], energy [B,T])
  - ``vocoder_v04.onnx`` (when ``--vocoder-ckpt`` is given):
      inputs:  (feats [B,T,C], voice_vec [B,V])
      outputs: (wav [B,S]) where S = T * 300
  - ``voices/spk_{i:03d}.bin`` (raw fp32, V * 4 bytes) and optional ``.fp16.bin`` (V * 2 bytes)
  - ``meta_v04.json``

Usage:
    uv run python training/export_onnx_v04.py \\
        --predictor-ckpt runs/v04_s1/checkpoints/ckpt_best.pt \\
        --vocoder-ckpt runs/v04_voc/checkpoints/voc_best.pt \\
        --out-dir runs/export/v04 --fp16-voices --verify
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from chotu_tts.models.v04_ipa.predictor import (
    N_POS_FEAT,
    ChotuV04Predictor,
    LoopedXSASWABlockV04,
    apply_rope,
    exclusive_self_attention_proj,
)
from chotu_tts.models.v04_ipa.vocoder import FS, N_BINS, ChotuV04Vocoder
from chotu_tts.models.v04_ipa.voice_layout import VoiceLayout


def _require_onnx():
    try:
        import onnx  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "ONNX export requires the 'onnx' package. Install it with: uv pip install onnx onnxruntime"
        ) from exc
    return onnx


def _make_radix16x32_tables() -> tuple[np.ndarray, ...]:
    """Cooley-Tukey 512 = 16 * 32 DFT matrices + twiddle factors (~14 KB)."""
    n1 = np.arange(16, dtype=np.float64)[:, None]
    k1 = np.arange(16, dtype=np.float64)[None, :]
    ang16 = 2.0 * np.pi * n1 * k1 / 16.0
    f16_re = np.cos(ang16).astype(np.float32)
    f16_im = (-np.sin(ang16)).astype(np.float32)

    n2 = np.arange(32, dtype=np.float64)[:, None]
    k2 = np.arange(32, dtype=np.float64)[None, :]
    ang32 = 2.0 * np.pi * n2 * k2 / 32.0
    f32_re = np.cos(ang32).astype(np.float32)
    f32_im = (-np.sin(ang32)).astype(np.float32)

    ang_tw = 2.0 * np.pi * n2 * k1 / 512.0
    tw_re = np.cos(ang_tw).astype(np.float32)
    tw_im = (-np.sin(ang_tw)).astype(np.float32)
    return f16_re, f16_im, f32_re, f32_im, tw_re, tw_im


def _run_looped_block_dynamic(
    blk: LoopedXSASWABlockV04,
    x: torch.Tensor,
    sink_k: torch.Tensor,
    sink_v: torch.Tensor,
    mask: torch.Tensor,
    film: torch.Tensor,
) -> torch.Tensor:
    """Dynamic-length equivalent of ``LoopedXSASWABlockV04.forward`` for ONNX export.

    Unlike the cached block-bias path in ``forward()``, every position tensor and
    sliding-window attention mask is computed from ``x.shape[1]`` so the exported
    ONNX graph supports arbitrary dynamic sequence lengths.
    """
    bsz, seq_len, _ = x.shape
    device = x.device
    pos = torch.arange(seq_len, device=device, dtype=torch.int64)
    freqs = pos.to(dtype=blk.inv_freq.dtype).unsqueeze(-1) * blk.inv_freq.unsqueeze(0)
    cos = torch.cos(freqs).unsqueeze(0).unsqueeze(0)
    sin = torch.sin(freqs).unsqueeze(0).unsqueeze(0)

    q_pos = pos.unsqueeze(1)
    k_pos = pos.unsqueeze(0)
    win_valid = (k_pos >= (q_pos - blk.window + 1)) & (k_pos <= (q_pos + blk.lookahead))
    sink_valid = torch.ones((seq_len, blk.num_sinks), device=device, dtype=torch.bool)
    win_with_sinks = torch.cat((sink_valid, win_valid), dim=1).unsqueeze(0).unsqueeze(0)

    key_valid = mask.to(dtype=torch.bool)
    sink_pad = torch.ones((bsz, 1, 1, blk.num_sinks), device=device, dtype=torch.bool)
    pad_valid = torch.cat((sink_pad, key_valid.unsqueeze(1).unsqueeze(2)), dim=-1)
    valid = win_with_sinks & pad_valid

    neg_inf = torch.tensor(-1e9, device=device, dtype=x.dtype)
    zero = torch.tensor(0.0, device=device, dtype=x.dtype)
    attn_bias = torch.where(valid, zero, neg_inf)

    mask_f = mask.to(dtype=x.dtype).unsqueeze(-1)
    h = x
    for loop_idx in range(blk.num_loops):
        h_in = blk.norm1(h + blk.loop_emb[loop_idx])
        scale = film[:, loop_idx, 0].unsqueeze(1)
        shift = film[:, loop_idx, 1].unsqueeze(1)
        h_in = h_in * (1.0 + scale) + shift

        qkv = blk.qkv(h_in).view(bsz, seq_len, 3, blk.num_heads, blk.head_dim)
        q = apply_rope(qkv[:, :, 0].transpose(1, 2), cos, sin)
        k = apply_rope(qkv[:, :, 1].transpose(1, 2), cos, sin)
        v = qkv[:, :, 2].transpose(1, 2)

        k_full = torch.cat((sink_k[:, loop_idx], k), dim=2)
        v_full = torch.cat((sink_v[:, loop_idx], v), dim=2)

        scores = torch.matmul(q, k_full.transpose(-2, -1)) * blk.scale
        attn = torch.softmax(scores + attn_bias, dim=-1)
        y = torch.matmul(attn, v_full)

        z = exclusive_self_attention_proj(y, v)
        z = z.transpose(1, 2).contiguous().view(bsz, seq_len, blk.dim)
        h = h + blk.out_proj(z)
        h = h + blk.ffn(blk.norm2(h))
        h = h * mask_f
    return h


class _EncoderV04Wrapper(nn.Module):
    def __init__(self, pred: ChotuV04Predictor) -> None:
        super().__init__()
        self.pred = pred
        self.slices = pred.layout.slices()
        self.enc_sink_n = pred.enc_loops * pred.enc_sinks * pred.enc_dim

    def forward(
        self,
        ids: torch.Tensor,
        stress: torch.Tensor,
        tone: torch.Tensor,
        p_mask: torch.Tensor,
        voice_vec: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = ids.shape[0]
        p = self.pred
        enc_spk = voice_vec[:, self.slices["enc_spk"]]
        enc_film = voice_vec[:, self.slices["enc_film"]].view(bsz, p.enc_loops, 2, p.enc_dim)
        sk = voice_vec[:, self.slices["sink_k"]][:, : self.enc_sink_n].view(bsz, *p._enc_sink_shape)
        sv = voice_vec[:, self.slices["sink_v"]][:, : self.enc_sink_n].view(bsz, *p._enc_sink_shape)

        x = p.emb(ids) + enc_spk.unsqueeze(1) + p.stress_emb(stress) + p.tone_emb(tone)
        x = x * p_mask.to(dtype=x.dtype).unsqueeze(-1)
        enc = _run_looped_block_dynamic(p.encoder, x, sink_k=sk, sink_v=sv, mask=p_mask, film=enc_film)
        log_dur = p.dur_head(enc).squeeze(-1)
        return enc, log_dur


class _DecoderV04Wrapper(nn.Module):
    def __init__(self, pred: ChotuV04Predictor) -> None:
        super().__init__()
        self.pred = pred
        self.slices = pred.layout.slices()
        self.enc_sink_n = pred.enc_loops * pred.enc_sinks * pred.enc_dim

    def forward(
        self,
        exp_enc: torch.Tensor,
        pos: torch.Tensor,
        f_mask: torch.Tensor,
        voice_vec: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = exp_enc.shape[0]
        p = self.pred
        dec_proj = voice_vec[:, self.slices["dec_proj"]]
        dec_film = voice_vec[:, self.slices["dec_film"]].view(bsz, p.dec_loops, 2, p.dec_dim)
        sk = voice_vec[:, self.slices["sink_k"]][:, self.enc_sink_n :].view(bsz, *p._dec_sink_shape)
        sv = voice_vec[:, self.slices["sink_v"]][:, self.enc_sink_n :].view(bsz, *p._dec_sink_shape)

        h = p._decoder_hidden(exp_enc, pos, dec_proj)
        h = h * f_mask.to(dtype=h.dtype).unsqueeze(-1)
        h = _run_looped_block_dynamic(p.decoder, h, sink_k=sk, sink_v=sv, mask=f_mask, film=dec_film)
        return p._split_outputs(p.out_head(h))


class _VocoderV04Wrapper(nn.Module):
    """ONNX-friendly wrapper for ``ChotuV04Vocoder`` using radix 16x32 DFT/IDFT."""

    def __init__(self, voc: ChotuV04Vocoder, layout: VoiceLayout) -> None:
        super().__init__()
        self.voc = voc
        self.voc_film_slice = layout.slices()["voc_film"]
        self.num_blocks = len(voc.blocks)

        f16_re, f16_im, f32_re, f32_im, tw_re, tw_im = _make_radix16x32_tables()
        self.register_buffer("f16_re", torch.from_numpy(f16_re))
        self.register_buffer("f16_im", torch.from_numpy(f16_im))
        self.register_buffer("f32_re", torch.from_numpy(f32_re))
        self.register_buffer("f32_im", torch.from_numpy(f32_im))
        self.register_buffer("tw_re", torch.from_numpy(tw_re))
        self.register_buffer("tw_im", torch.from_numpy(tw_im))
        self.register_buffer("conj_idx", torch.arange(N_BINS - 2, 0, -1, dtype=torch.long))

    def _rfft_512(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n_batch = x.shape[0]
        x_mat = x.view(n_batch, 32, 16)
        u_re = torch.matmul(self.f32_re, x_mat)
        u_im = torch.matmul(self.f32_im, x_mat)
        g_re = u_re * self.tw_re - u_im * self.tw_im
        g_im = u_re * self.tw_im + u_im * self.tw_re
        y_re = torch.matmul(g_re, self.f16_re) - torch.matmul(g_im, self.f16_im)
        y_im = torch.matmul(g_re, self.f16_im) + torch.matmul(g_im, self.f16_re)
        y_re_flat = y_re.transpose(1, 2).contiguous().view(n_batch, 512)
        y_im_flat = y_im.transpose(1, 2).contiguous().view(n_batch, 512)
        return y_re_flat[:, :N_BINS], y_im_flat[:, :N_BINS]

    def _irfft_512(self, y_re: torch.Tensor, y_im: torch.Tensor) -> torch.Tensor:
        n_batch = y_re.shape[0]
        full_re = torch.cat((y_re, y_re.index_select(1, self.conj_idx)), dim=1)
        full_im = torch.cat((y_im, -y_im.index_select(1, self.conj_idx)), dim=1)
        f_mat_re = full_re.view(n_batch, 16, 32).transpose(1, 2)
        f_mat_im = full_im.view(n_batch, 16, 32).transpose(1, 2)
        u_re = torch.matmul(f_mat_re, self.f16_re) + torch.matmul(f_mat_im, self.f16_im)
        u_im = -torch.matmul(f_mat_re, self.f16_im) + torch.matmul(f_mat_im, self.f16_re)
        g_re = u_re * self.tw_re + u_im * self.tw_im
        g_im = -u_re * self.tw_im + u_im * self.tw_re
        x_re = torch.matmul(self.f32_re, g_re) + torch.matmul(self.f32_im, g_im)
        return x_re.view(n_batch, 512) / 512.0

    def forward(self, feats: torch.Tensor, voice_vec: torch.Tensor) -> torch.Tensor:
        v = self.voc
        bsz, t_syn, _ = feats.shape
        n_frames = bsz * t_syn

        log_f0_80 = feats[:, :, 0]
        v_80 = feats[:, :, 1]
        mcep_80 = feats[:, :, 2 : 2 + v.n_mcep]
        bap_80 = feats[:, :, 2 + v.n_mcep : 2 + v.n_mcep + v.n_bap]
        lat_80 = feats[:, :, 2 + v.n_mcep + v.n_bap : 2 + v.n_mcep + v.n_bap + v.latent_dim]
        energy_80 = feats[:, :, -1]

        voc_film = voice_vec[:, self.voc_film_slice].view(bsz, self.num_blocks, 2, v.dim)
        v_c = torch.clamp(v_80, 0.0, 1.0)
        feat_in = torch.cat(
            [
                ((log_f0_80 - 5.2) * 2.5).unsqueeze(-1),
                v_c.unsqueeze(-1),
                mcep_80 * 0.25,
                bap_80,
                lat_80,
                energy_80.unsqueeze(-1),
            ],
            dim=-1,
        ).transpose(1, 2)

        h = v.stem[1](v.stem[0](F.pad(feat_in, (v.stem_pad_left, v.la))))
        for bi, blk in enumerate(v.blocks):
            h = blk(h, voc_film[:, bi, 0].unsqueeze(-1), voc_film[:, bi, 1].unsqueeze(-1))
        h_norm_t = v.out_norm(h).transpose(1, 2)
        raw_r = v.tilt_head(h_norm_t)
        h48 = v.head_act(v.head0(h_norm_t))

        two_pi = 2.0 * math.pi
        f0_s = torch.exp(torch.clamp(log_f0_80, 3.85, 6.2))
        dphi = (two_pi / FS) * f0_s * v.hop_out
        dphi = dphi - two_pi * torch.floor(dphi / two_pi)
        p_end = torch.cumsum(dphi, dim=1)
        p_start = torch.cat(
            [torch.zeros((bsz, 1), device=feats.device, dtype=feats.dtype), p_end[:, :-1]],
            dim=1,
        )
        p_start = p_start - two_pi * torch.floor(p_start / two_pi)

        idx = (torch.arange(t_syn, device=feats.device, dtype=torch.int64) * 7) % 64
        mod = idx.to(f0_s.dtype)
        f0_mod = f0_s * (1.0 + v.jitter * torch.sin(mod * 1.7))
        omega = (two_pi / FS) * f0_mod.unsqueeze(-1)
        theta = p_start.unsqueeze(-1) + omega * v.win_n.view(1, 1, v.win_out)
        k_nyq = torch.clamp(torch.floor((0.45 * FS) / f0_mod), min=1.0).unsqueeze(-1)
        r = 0.55 + 0.435 * torch.sigmoid(raw_r + 1.5)
        r2 = r * r
        rk = torch.pow(r, k_nyq)
        cos_t = torch.cos(theta)
        num = (
            r * cos_t
            - r2
            - (rk * r) * torch.cos((k_nyq + 1.0) * theta)
            + (rk * r2) * torch.cos(k_nyq * theta)
        )
        denom = 1.0 - 2.0 * r * cos_t + r2
        rms = torch.sqrt(0.5 * r2 * (1.0 - rk * rk) / (1.0 - r2) + 1e-8)
        v_scaled = v_c.unsqueeze(-1) / rms
        shim = 1.0 + v.shimmer * torch.sin(mod * 2.3).view(1, -1, 1)
        h_frames = ((num / denom) * v_scaled * shim) * v.w_sqrt.view(1, 1, v.win_out)

        xh_re, xh_im = self._rfft_512(h_frames.reshape(n_frames, v.win_out))
        xh_re = xh_re.view(bsz, t_syn, N_BINS)
        xh_im = xh_im.view(bsz, t_syn, N_BINS)

        xh_re, xh_im = (
            xh_re * v.disp_cos - xh_im * v.disp_sin,
            xh_re * v.disp_sin + xh_im * v.disp_cos,
        )
        xh_re = xh_re * v.buzz_rolloff
        xh_im = xh_im * v.buzz_rolloff

        aper = torch.clamp(torch.matmul(bap_80, v.bap_mat), 0.03, 1.0)
        hnr = (v_c.unsqueeze(-1) * (1.0 - aper)).clamp(0.0, 1.0)
        harm_g = 0.5 + 0.5 * hnr
        noise_g = (1.0 - hnr) + v.breath_gain.clamp(min=0.0) * (1.0 - v_c.unsqueeze(-1))
        xh_re = xh_re * harm_g
        xh_im = xh_im * harm_g

        xn_re = v.noise_re.index_select(0, idx).unsqueeze(0)
        xn_im = v.noise_im.index_select(0, idx).unsqueeze(0)
        creak_g = 0.15 * torch.sigmoid(v.creak_head(h48)) * v_c.unsqueeze(-1)
        xh_re = xh_re + creak_g * v.creak_re.index_select(0, idx).unsqueeze(0)
        xh_im = xh_im + creak_g * v.creak_im.index_select(0, idx).unsqueeze(0)

        raw = v.head2(h48)
        nb = v.n_bins
        g_re_d, g_im_d, log_n_d = raw[:, :, :nb], raw[:, :, nb : 2 * nb], raw[:, :, 2 * nb :]

        mcep_proj = torch.matmul(mcep_80, v.phi_fused)
        log_env = torch.clamp(mcep_proj[:, :, :nb], -12.0, 6.0)
        phi_min = mcep_proj[:, :, nb:] * v.min_phase_scale
        gate = torch.sigmoid((mcep_80[:, :, 0:1] - v.silence_gate_thresh) * v.silence_gate_slope)
        env_mag = torch.exp(log_env) * gate

        g_re = env_mag * (1.0 + g_re_d)
        g_im = env_mag * g_im_d
        cp, sp = torch.cos(phi_min), torch.sin(phi_min)
        g_re, g_im = g_re * cp - g_im * sp, g_re * sp + g_im * cp

        n_mag = (
            env_mag
            * (1.0 - v_c.unsqueeze(-1) * (1.0 - aper))
            * torch.exp(torch.clamp(log_n_d, -4.0, 3.0))
            * noise_g
        )

        y_re = (xh_re * g_re - xh_im * g_im + xn_re * n_mag).reshape(n_frames, N_BINS)
        y_im = (xh_re * g_im + xh_im * g_re + xn_im * n_mag).reshape(n_frames, N_BINS)

        y_frames = self._irfft_512(y_re, y_im).view(bsz, t_syn, v.win_out) * v.w_sqrt.view(
            1, 1, v.win_out
        )
        prev_tails = torch.cat(
            [
                torch.zeros((bsz, 1, v.ola_tail), device=feats.device, dtype=feats.dtype),
                y_frames[:, :-1, v.hop_out :],
            ],
            dim=1,
        )
        out = torch.cat(
            [y_frames[:, :, : v.ola_tail] + prev_tails, y_frames[:, :, v.ola_tail : v.hop_out]],
            dim=2,
        ).reshape(bsz, t_syn * v.hop_out)
        return v._limit(out)


def _onnx_export(
    module: nn.Module,
    args: tuple[torch.Tensor, ...],
    out_path: Path,
    *,
    opset: int,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]],
) -> None:
    kwargs: dict[str, Any] = {
        "opset_version": opset,
        "input_names": input_names,
        "output_names": output_names,
        "dynamic_axes": dynamic_axes,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    torch.onnx.export(module, args, str(out_path), **kwargs)


def export_voices(
    voice_table: torch.Tensor | np.ndarray,
    layout: VoiceLayout,
    out_dir: str | Path,
    *,
    fp16: bool = False,
) -> dict[str, Any]:
    """Write ``voices/spk_{i:03d}.bin`` (fp32) and optional ``.fp16.bin``."""
    out_root = Path(out_dir)
    voices_dir = out_root / "voices"
    voices_dir.mkdir(parents=True, exist_ok=True)

    if isinstance(voice_table, torch.Tensor):
        table = voice_table.detach().cpu().to(torch.float32).numpy()
    else:
        table = np.asarray(voice_table, dtype=np.float32)

    if table.ndim != 2 or table.shape[1] != layout.total:
        raise ValueError(f"voice_table must have shape [N, {layout.total}], got {table.shape}")

    files: list[str] = []
    files_fp16: list[str] = []
    for i in range(table.shape[0]):
        vec = np.ascontiguousarray(table[i], dtype="<f4")
        p32 = voices_dir / f"spk_{i:03d}.bin"
        p32.write_bytes(vec.tobytes())
        files.append(p32.name)
        if fp16:
            vec16 = np.ascontiguousarray(vec, dtype="<f2")
            p16 = voices_dir / f"spk_{i:03d}.fp16.bin"
            p16.write_bytes(vec16.tobytes())
            files_fp16.append(p16.name)

    return {
        "num_speakers": int(table.shape[0]),
        "voice_floats": layout.total,
        "nbytes_fp32": layout.nbytes_fp32,
        "nbytes_fp16": layout.nbytes_fp16 if fp16 else None,
        "files": files,
        "files_fp16": files_fp16,
    }


def load_predictor_ckpt(ckpt_path: str | Path) -> ChotuV04Predictor:
    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ckpt.get("model_config") or ckpt.get("predictor_config") or {}
    model = ChotuV04Predictor(cfg)
    state = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt
    model.load_state_dict(state, strict=True)
    return model.eval()


def load_vocoder_ckpt(ckpt_path: str | Path) -> ChotuV04Vocoder:
    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ckpt.get("vocoder_config") or ckpt.get("model_config") or {}
    model = ChotuV04Vocoder(cfg)
    state = ckpt.get("vocoder_state_dict") or ckpt.get("state_dict") or ckpt
    model.load_state_dict(state, strict=True)
    return model.eval()


def load_vocoder_voice_table(ckpt_path: str | Path) -> torch.Tensor | None:
    """Return ``voice_table`` from a v0.4 vocoder checkpoint if present."""
    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "voice_table" in ckpt and ckpt["voice_table"] is not None:
        return torch.as_tensor(ckpt["voice_table"], dtype=torch.float32).detach().cpu()
    return None


def _verify_parity(
    out_dir: Path,
    pred: ChotuV04Predictor,
    voice_table: torch.Tensor,
    voc_wrapper: _VocoderV04Wrapper | None,
    enc_args: tuple[torch.Tensor, ...],
    dec_args: tuple[torch.Tensor, ...],
    voc_args: tuple[torch.Tensor, ...] | None,
    atol: float = 1e-4,
) -> dict[str, float]:
    import onnxruntime as ort  # type: ignore[import-not-found]

    report: dict[str, float] = {}
    with torch.no_grad():
        # Encoder (compare against ChotuV04Predictor.encode_phonemes_voice, not wrapper)
        ids, stress, tone, p_mask, vvec = enc_args
        parts = pred.layout.unpack(vvec)
        enc_pt = [
            t.numpy()
            for t in pred.encode_phonemes_voice(
                ids,
                parts["enc_spk"],
                p_mask=p_mask,
                enc_sink_k=parts["sink_k"],
                enc_sink_v=parts["sink_v"],
                enc_film=parts["enc_film"],
                stress=stress,
                tone=tone,
            )
        ]
        enc_sess = ort.InferenceSession(str(out_dir / "encoder_v04.onnx"), providers=["CPUExecutionProvider"])
        enc_names = ["ids", "stress", "tone", "p_mask", "voice_vec"]
        enc_ort = enc_sess.run(None, {k: v.numpy() for k, v in zip(enc_names, enc_args)})
        report["encoder_max_abs"] = float(max(np.max(np.abs(a - b)) for a, b in zip(enc_pt, enc_ort)))

        # Decoder (compare against ChotuV04Predictor.decode_frames_voice, not wrapper)
        exp_enc, pos, f_mask, dvvec = dec_args
        dparts = pred.layout.unpack(dvvec)
        dsk, dsv = pred._dec_sinks(dparts)
        dec_pt = [
            t.numpy()
            for t in pred.decode_frames_voice(
                exp_enc,
                pos,
                dparts["dec_proj"],
                dparts["dec_film"].view(exp_enc.shape[0], pred.dec_loops, 2, pred.dec_dim),
                dsk,
                dsv,
                f_mask=f_mask,
            )
        ]
        dec_sess = ort.InferenceSession(str(out_dir / "decoder_v04.onnx"), providers=["CPUExecutionProvider"])
        dec_names = ["exp_enc", "pos", "f_mask", "voice_vec"]
        dec_ort = dec_sess.run(None, {k: v.numpy() for k, v in zip(dec_names, dec_args)})
        report["decoder_max_abs"] = float(max(np.max(np.abs(a - b)) for a, b in zip(dec_pt, dec_ort)))

        # Vocoder (compare against original ChotuV04Vocoder, not the wrapper).
        if voc_wrapper is not None and voc_args is not None:
            feats, vv = voc_args
            v = voc_wrapper.voc
            bsz = feats.shape[0]
            log_f0_80 = feats[:, :, 0]
            v_80 = feats[:, :, 1]
            mcep_80 = feats[:, :, 2 : 2 + v.n_mcep]
            bap_80 = feats[:, :, 2 + v.n_mcep : 2 + v.n_mcep + v.n_bap]
            lat_80 = feats[:, :, 2 + v.n_mcep + v.n_bap : 2 + v.n_mcep + v.n_bap + v.latent_dim]
            energy_80 = feats[:, :, -1]
            voc_film = vv[:, voc_wrapper.voc_film_slice].view(bsz, voc_wrapper.num_blocks, 2, v.dim)
            voc_pt = v(log_f0_80, v_80, mcep_80, bap_80, lat_80, energy_80, voc_film).numpy()
            voc_sess = ort.InferenceSession(str(out_dir / "vocoder_v04.onnx"), providers=["CPUExecutionProvider"])
            voc_ort = voc_sess.run(None, {"feats": feats.numpy(), "voice_vec": vv.numpy()})[0]
            report["vocoder_max_abs"] = float(np.max(np.abs(voc_pt - voc_ort)))

    for name, diff in report.items():
        lim = 5e-3 if name == "vocoder_max_abs" else atol
        if diff > lim:
            print(f"[verify] WARNING: {name}={diff:.3e} exceeds atol={lim:.1e}", flush=True)
        else:
            print(f"[verify] OK: {name}={diff:.3e}", flush=True)
    return report


def _validate_vocoder_compat(pred: ChotuV04Predictor, voc: ChotuV04Vocoder) -> None:
    expected_voc_film = len(voc.blocks) * 2 * voc.dim
    if pred.layout.voc_film != expected_voc_film:
        raise ValueError(
            f"Vocoder FiLM size mismatch: predictor layout has voc_film={pred.layout.voc_film}, "
            f"but vocoder expects {expected_voc_film} (blocks={len(voc.blocks)}, dim={voc.dim})."
        )
    if voc.n_mcep != pred.n_mcep or voc.n_bap != pred.n_bap or voc.latent_dim != pred.n_latent:
        raise ValueError(
            f"Vocoder feature dims mismatch: predictor has "
            f"(n_mcep={pred.n_mcep}, n_bap={pred.n_bap}, n_latent={pred.n_latent}), "
            f"but vocoder has (n_mcep={voc.n_mcep}, n_bap={voc.n_bap}, latent_dim={voc.latent_dim})."
        )


def export_v04(
    predictor: ChotuV04Predictor,
    out_dir: str | Path,
    *,
    vocoder: ChotuV04Vocoder | None = None,
    voc_voice_table: torch.Tensor | np.ndarray | None = None,
    opset: int = 17,
    fp16_voices: bool = False,
    verify: bool = False,
) -> dict[str, Any]:
    """Export Chotu v0.4 predictor (and optional vocoder) + voices + metadata to ``out_dir``."""
    _require_onnx()
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    pred = predictor.cpu().eval()
    voc = vocoder.cpu().eval() if vocoder is not None else None
    layout = pred.layout

    if voc is not None:
        _validate_vocoder_compat(pred, voc)

    voice_table = pred.voice_table.detach().cpu().clone().to(torch.float32)
    merged_voc_film = False
    if voc is not None and voc_voice_table is not None:
        voc_vt = (
            voc_voice_table.detach().cpu().to(torch.float32)
            if isinstance(voc_voice_table, torch.Tensor)
            else torch.as_tensor(voc_voice_table, dtype=torch.float32)
        )
        if tuple(voc_vt.shape) != tuple(voice_table.shape):
            raise ValueError(
                f"voc_voice_table shape {tuple(voc_vt.shape)} does not match "
                f"predictor voice_table shape {tuple(voice_table.shape)}"
            )
        sl = layout.slices()["voc_film"]
        voice_table[:, sl] = voc_vt[:, sl]
        merged_voc_film = True

    enc_wrapper = _EncoderV04Wrapper(pred).eval()
    dec_wrapper = _DecoderV04Wrapper(pred).eval()
    voc_wrapper = _VocoderV04Wrapper(voc, layout).eval() if voc is not None else None

    # Dummy inputs (small sequence lengths for fast export; all graphs are dynamic in B, P/T).
    bsz, p_len, t_len = 1, 12, 20
    ids = torch.randint(0, pred.vocab_size, (bsz, p_len), dtype=torch.int64)
    stress = torch.zeros((bsz, p_len), dtype=torch.int64)
    tone = torch.zeros((bsz, p_len), dtype=torch.int64)
    p_mask = torch.ones((bsz, p_len), dtype=torch.float32)
    voice_vec = voice_table[:1].clone()

    enc_path = out_root / "encoder_v04.onnx"
    _onnx_export(
        enc_wrapper,
        (ids, stress, tone, p_mask, voice_vec),
        enc_path,
        opset=opset,
        input_names=["ids", "stress", "tone", "p_mask", "voice_vec"],
        output_names=["enc", "log_dur"],
        dynamic_axes={
            "ids": {0: "B", 1: "P"},
            "stress": {0: "B", 1: "P"},
            "tone": {0: "B", 1: "P"},
            "p_mask": {0: "B", 1: "P"},
            "voice_vec": {0: "B"},
            "enc": {0: "B", 1: "P"},
            "log_dur": {0: "B", 1: "P"},
        },
    )

    exp_enc = torch.randn((bsz, t_len, pred.enc_dim), dtype=torch.float32)
    pos = torch.randn((bsz, t_len, N_POS_FEAT), dtype=torch.float32)
    f_mask = torch.ones((bsz, t_len), dtype=torch.float32)
    dec_path = out_root / "decoder_v04.onnx"
    _onnx_export(
        dec_wrapper,
        (exp_enc, pos, f_mask, voice_vec),
        dec_path,
        opset=opset,
        input_names=["exp_enc", "pos", "f_mask", "voice_vec"],
        output_names=["lf0", "voi", "mcep", "bap", "latent", "energy"],
        dynamic_axes={
            "exp_enc": {0: "B", 1: "T"},
            "pos": {0: "B", 1: "T"},
            "f_mask": {0: "B", 1: "T"},
            "voice_vec": {0: "B"},
            "lf0": {0: "B", 1: "T"},
            "voi": {0: "B", 1: "T"},
            "mcep": {0: "B", 1: "T"},
            "bap": {0: "B", 1: "T"},
            "latent": {0: "B", 1: "T"},
            "energy": {0: "B", 1: "T"},
        },
    )

    voc_path: Path | None = None
    voc_args: tuple[torch.Tensor, ...] | None = None
    if voc_wrapper is not None and voc is not None:
        voc_path = out_root / "vocoder_v04.onnx"
        feats = torch.randn((bsz, t_len, voc.in_dim), dtype=torch.float32)
        feats[:, :, 0] = 5.0
        feats[:, :, 1] = 0.5
        voc_args = (feats, voice_vec)
        _onnx_export(
            voc_wrapper,
            voc_args,
            voc_path,
            opset=opset,
            input_names=["feats", "voice_vec"],
            output_names=["wav"],
            dynamic_axes={
                "feats": {0: "B", 1: "T"},
                "voice_vec": {0: "B"},
                "wav": {0: "B", 1: "S"},
            },
        )

    voice_info = export_voices(voice_table, layout, out_root, fp16=fp16_voices)

    meta: dict[str, Any] = {
        "version": "0.4",
        "predictor_config": pred.config(),
        "vocoder_config": voc.config() if voc is not None else dict(pred.vocoder_cfg),
        "voice_floats": layout.total,
        "voice_slices": {name: [sl.start, sl.stop] for name, sl in layout.slices().items()},
        "pad_id": pred.pad_id,
        "frame_rate_hz": 80,
        "sample_rate": FS,
        "hop_size": voc.hop_out if voc is not None else 300,
        "num_speakers": voice_info["num_speakers"],
        "has_vocoder": voc_path is not None,
        "merged_voc_film_from_vocoder_ckpt": merged_voc_film,
        "opset": opset,
        "files": {
            "encoder": enc_path.name,
            "decoder": dec_path.name,
            "vocoder": voc_path.name if voc_path is not None else None,
            "voices_dir": "voices",
        },
        "voices": voice_info,
    }
    meta_path = out_root / "meta_v04.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if verify:
        try:
            meta["verify"] = _verify_parity(
                out_root,
                pred,
                voice_table,
                voc_wrapper,
                (ids, stress, tone, p_mask, voice_vec),
                (exp_enc, pos, f_mask, voice_vec),
                voc_args,
            )
        except ImportError:
            print("[verify] onnxruntime not installed; skipping parity check", flush=True)

    return meta


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Export Chotu-TTS v0.4 models to ONNX.")
    ap.add_argument("--predictor-ckpt", type=Path, required=True, help="Predictor checkpoint (.pt).")
    ap.add_argument("--vocoder-ckpt", type=Path, default=None, help="Optional vocoder checkpoint (.pt).")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for ONNX + voices.")
    ap.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17).")
    ap.add_argument("--fp16-voices", action="store_true", help="Also write .fp16.bin voice files.")
    ap.add_argument("--verify", action="store_true", help="Verify ONNX Runtime parity against PyTorch.")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _require_onnx()
    pred = load_predictor_ckpt(args.predictor_ckpt)
    voc = load_vocoder_ckpt(args.vocoder_ckpt) if args.vocoder_ckpt is not None else None
    voc_vt = load_vocoder_voice_table(args.vocoder_ckpt) if args.vocoder_ckpt is not None else None
    meta = export_v04(
        pred,
        args.out_dir,
        vocoder=voc,
        voc_voice_table=voc_vt,
        opset=args.opset,
        fp16_voices=args.fp16_voices,
        verify=args.verify,
    )
    print(
        f"[export_v04] Exported to {args.out_dir} "
        f"(speakers={meta['num_speakers']}, voice_floats={meta['voice_floats']}, "
        f"vocoder={'yes' if meta['has_vocoder'] else 'no'}, "
        f"merged_voc_film={'yes' if meta['merged_voc_film_from_vocoder_ckpt'] else 'no'})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
