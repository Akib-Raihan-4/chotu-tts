"""Chotu-TTS v0.4 DSP neural vocoder (native 80 Hz, hop 300 @ 24 kHz).

ConvNeXt stack with per-block FiLM supplied by the voice file, a harmonic
glottal source with dispersion and anti-buzz rolloff, and overlap-add.

v0.4 fixes over the first cut:
  * config-driven mcep/bap/latent sizes, validated;
  * ``lookahead`` bounds checked, ``lookahead == 0`` streaming works;
  * frame mask accepted by ``forward``;
  * noise-table offset is randomized in training and explicit in streaming;
  * harmonic/noise balance derived from voicing + aperiodicity (no blind head);
  * true first-order all-pass phase dispersion, cos/sin cached as buffers;
  * time-chunked synthesis to bound memory;
  * soft limiter instead of a hard clamp;
  * deterministic jitter/shimmer, breathiness and high-frequency anti-buzz;
  * ``ChannelLayerNorm1d`` named for what it actually is.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FS = 24000
HOP_80HZ = 300
WIN_OUT = 512
OLA_TAIL = 212
N_BINS = 257
N_MCEP = 48
N_BAP = 5
N_LATENT = 32
BLK_DILATIONS = (1, 2, 4, 8)
BLK_PADS = tuple(6 * d for d in BLK_DILATIONS)  # (6, 12, 24, 48) -> 90
CONV_BUF_LEN = sum(BLK_PADS)
DISP_COEFF = 0.6  # first-order all-pass coefficient
SYNTH_CHUNK = 256  # frames per chunk in the non-streaming path


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def make_mel_basis(n_bins: int = N_BINS, n_mcep: int = N_MCEP, fs: int = FS) -> np.ndarray:
    freqs = np.linspace(0.0, fs / 2.0, n_bins, dtype=np.float64)
    u = _hz_to_mel(freqs) / _hz_to_mel(np.array(fs / 2.0, dtype=np.float64))
    m = np.arange(n_mcep, dtype=np.float64)[:, None]
    return np.cos(np.pi * m * u[None, :]).astype(np.float32)


def make_phi_min(phi_syn: np.ndarray, n_fft: int = WIN_OUT) -> np.ndarray:
    n_bins = n_fft // 2 + 1
    eye = np.eye(n_bins, dtype=np.float64)
    ceps = np.fft.irfft(eye, n=n_fft, axis=1)
    win = np.zeros(n_fft, dtype=np.float64)
    win[0] = 1.0
    win[1 : n_fft // 2] = 2.0
    win[n_fft // 2] = 1.0
    spec_min = np.fft.rfft(ceps * win[None, :], n=n_fft, axis=1)
    phi_min_mat = (-spec_min.imag).astype(np.float64)
    return (phi_syn.astype(np.float64) @ phi_min_mat).astype(np.float32)


def make_bap_matrix(n_bins: int = N_BINS, fs: int = FS, n_bap: int = N_BAP) -> np.ndarray:
    edges = (0.0, 1000.0, 2000.0, 4000.0, 8000.0, fs / 2.0)
    freqs = np.linspace(0.0, fs / 2.0, n_bins, dtype=np.float64)
    centers = np.array(
        [0.5 * (edges[min(i, 5)] + edges[min(i + 1, 5)]) for i in range(n_bap)], dtype=np.float64
    )
    mat = np.zeros((n_bap, n_bins), dtype=np.float64)
    for i in range(n_bap):
        left = centers[i - 1] if i > 0 else -1.0
        mid = centers[i]
        right = centers[i + 1] if i + 1 < n_bap else fs
        up = np.ones(n_bins) if i == 0 else np.clip((freqs - left) / max(mid - left, 1e-8), 0.0, 1.0)
        dn = (
            np.ones(n_bins)
            if i == n_bap - 1
            else np.clip((right - freqs) / max(right - mid, 1e-8), 0.0, 1.0)
        )
        mat[i] = np.minimum(up, dn)
    mat = mat / np.maximum(mat.sum(axis=0, keepdims=True), 1e-8)
    return mat.astype(np.float32)


def make_dispersion(n_bins: int = N_BINS, coeff: float = DISP_COEFF) -> np.ndarray:
    """Phase of a first-order all-pass H(z) = (z^-1 + a) / (1 + a z^-1)."""
    w = np.linspace(0.0, np.pi, n_bins)
    z = np.exp(-1j * w)
    return np.angle((z + coeff) / (1.0 + coeff * z)).astype(np.float32)


class ChannelLayerNorm1d(nn.Module):
    """LayerNorm over the channel dim of [B, C, T] (frame-local statistics)."""

    def __init__(self, channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=1, keepdim=True)
        return (x - mean) * torch.rsqrt(var + self.eps) * self.weight + self.bias


class Snake(nn.Module):
    """Snake activation on the last dim: ``x + sin(alpha*x)^2 / alpha``."""

    def __init__(self, channels: int, alpha_init: float = 1.0) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.full((1, 1, channels), float(alpha_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.alpha.clamp(min=1e-4)
        return x + torch.sin(a * x).pow(2) / a


class CausalConvNeXt1dBlockFiLM(nn.Module):
    def __init__(self, dim: int, mid_dim: int, kernel_size: int = 7, dilation: int = 1) -> None:
        super().__init__()
        self.pad_left = (kernel_size - 1) * dilation
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, dilation=dilation, groups=dim)
        self.norm = ChannelLayerNorm1d(dim)
        self.pw1 = nn.Conv1d(dim, mid_dim, kernel_size=1)
        self.act = Snake(mid_dim)
        self.pw2 = nn.Conv1d(mid_dim, dim, kernel_size=1)

    def forward(self, x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
        h = self.dwconv(F.pad(x, (self.pad_left, 0)))
        h = self.norm(h) * (1.0 + scale) + shift
        h_t = h.transpose(1, 2)
        h_t = self.act(F.linear(h_t, self.pw1.weight.squeeze(-1), self.pw1.bias))
        h_t = F.linear(h_t, self.pw2.weight.squeeze(-1), self.pw2.bias)
        return x + h_t.transpose(1, 2)

    def forward_stream(
        self, x: torch.Tensor, buf: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_cat = torch.cat([buf, x], dim=2)
        new_buf = x_cat[:, :, -self.pad_left :]
        h = self.dwconv(x_cat)
        h = self.norm(h) * (1.0 + scale) + shift
        h_t = h.transpose(1, 2)
        h_t = self.act(F.linear(h_t, self.pw1.weight.squeeze(-1), self.pw1.bias))
        h_t = F.linear(h_t, self.pw2.weight.squeeze(-1), self.pw2.bias)
        return x + h_t.transpose(1, 2), new_buf


class ChotuV04Vocoder(nn.Module):
    """Chotu v0.4 vocoder: per-voice FiLM values are passed in directly."""

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        super().__init__()
        c = cfg or {}
        self.dim = int(c.get("dim", 120))
        self.mid_dim = int(c.get("mid_dim", 240))
        self.head_mid = int(c.get("head_mid", 48))
        self.latent_dim = int(c.get("latent_dim", N_LATENT))
        self.n_mcep = int(c.get("n_mcep", N_MCEP))
        self.n_bap = int(c.get("n_bap", N_BAP))
        self.la = int(c.get("lookahead", 1))
        if not 0 <= self.la <= 4:
            raise ValueError(f"lookahead must be in [0, 4], got {self.la}")
        self.silence_gate_thresh = float(c.get("silence_gate_thresh", -9.0))
        self.silence_gate_slope = float(c.get("silence_gate_slope", 1.5))

        self.in_dim = 1 + 1 + self.n_mcep + self.n_bap + self.latent_dim + 1
        self.stem_pad_left = 4 - self.la  # 0..4 by construction
        self.stem = nn.Sequential(
            nn.Conv1d(self.in_dim, self.dim, kernel_size=5, padding=0),
            ChannelLayerNorm1d(self.dim),
        )
        self.blocks = nn.ModuleList(
            [
                CausalConvNeXt1dBlockFiLM(self.dim, self.mid_dim, kernel_size=7, dilation=d)
                for d in BLK_DILATIONS
            ]
        )
        self.out_norm = ChannelLayerNorm1d(self.dim)
        self.head0 = nn.Linear(self.dim, self.head_mid)
        self.head_act = Snake(self.head_mid)

        self.hop_out = HOP_80HZ
        self.win_out = WIN_OUT
        self.ola_tail = OLA_TAIL
        self.n_bins = N_BINS

        self.head2 = nn.Linear(self.head_mid, 3 * self.n_bins)
        self.tilt_head = nn.Linear(self.dim, 1)
        self.creak_head = nn.Linear(self.head_mid, 1)
        self.breath_gain = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.jitter = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.shimmer = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.min_phase_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

        w = np.ones(self.win_out, dtype=np.float32)
        ov = self.ola_tail
        ramp = 0.5 * (1.0 - np.cos(np.pi * (np.arange(ov, dtype=np.float32) + 0.5) / ov))
        w[:ov] = ramp
        w[-ov:] = ramp[::-1]
        w_sqrt = np.sqrt(w).astype(np.float32)

        phi_syn = make_mel_basis(self.n_bins, self.n_mcep, FS)
        phi_min = make_phi_min(phi_syn, self.win_out)
        phi_fused = np.concatenate([phi_syn, phi_min], axis=1).astype(np.float32)
        bap_mat = make_bap_matrix(self.n_bins, FS, self.n_bap)

        freqs = np.linspace(0.0, FS / 2.0, self.n_bins)
        rolloff = (1.0 / (1.0 + (freqs / 7000.0) ** 4)).astype(np.float32)
        disp = make_dispersion(self.n_bins)

        self.register_buffer("w_sqrt", torch.from_numpy(w_sqrt))
        self.register_buffer("win_n", torch.arange(self.win_out, dtype=torch.float32))
        self.register_buffer("phi_fused", torch.from_numpy(phi_fused))
        self.register_buffer("bap_mat", torch.from_numpy(bap_mat))
        self.register_buffer("buzz_rolloff", torch.from_numpy(rolloff))
        self.register_buffer("disp_cos", torch.from_numpy(np.cos(disp)))
        self.register_buffer("disp_sin", torch.from_numpy(np.sin(disp)))

        rng = np.random.default_rng(12345)
        n_frames = 64
        noise_spec = np.fft.rfft(
            rng.standard_normal((n_frames, self.win_out)).astype(np.float32) * w_sqrt[None, :],
            axis=-1,
        )
        self.register_buffer("noise_re", torch.from_numpy(noise_spec.real.astype(np.float32)))
        self.register_buffer("noise_im", torch.from_numpy(noise_spec.imag.astype(np.float32)))

        creak_wavs = np.zeros((n_frames, self.win_out), dtype=np.float32)
        for fi in range(n_frames):
            x = np.fft.rfft(rng.standard_normal(self.win_out).astype(np.float32))
            x[int(3000.0 * self.win_out / FS) + 1 :] = 0.0
            cr = np.fft.irfft(x, self.win_out).astype(np.float32)
            cr = cr / max(float(np.sqrt(np.mean(cr**2))), 1e-6)
            creak_wavs[fi] = cr * w_sqrt
        creak_spec = np.fft.rfft(creak_wavs, axis=-1)
        self.register_buffer("creak_re", torch.from_numpy(creak_spec.real.astype(np.float32)))
        self.register_buffer("creak_im", torch.from_numpy(creak_spec.imag.astype(np.float32)))

    def config(self) -> dict[str, Any]:
        return {
            "dim": self.dim,
            "mid_dim": self.mid_dim,
            "head_mid": self.head_mid,
            "latent_dim": self.latent_dim,
            "n_mcep": self.n_mcep,
            "n_bap": self.n_bap,
            "lookahead": self.la,
            "blocks": len(self.blocks),
            "silence_gate_thresh": self.silence_gate_thresh,
            "silence_gate_slope": self.silence_gate_slope,
        }

    def init_states(
        self,
        batch_size: int = 1,
        device: torch.device | None = None,
        noise_offset: torch.Tensor | None = None,
    ):
        dev = device or self.w_sqrt.device
        stem_buf = torch.zeros((batch_size, self.in_dim, self.stem_pad_left), device=dev)
        conv_buf = torch.zeros((batch_size, self.dim, CONV_BUF_LEN), device=dev)
        phase_state = torch.zeros((batch_size,), device=dev)
        ola_tail = torch.zeros((batch_size, self.ola_tail), device=dev)
        if noise_offset is None:
            noise_pos = torch.zeros((1,), device=dev, dtype=torch.int64)
        else:
            noise_pos = noise_offset.reshape(1).to(device=dev, dtype=torch.int64)
        return stem_buf, conv_buf, phase_state, ola_tail, noise_pos

    @staticmethod
    def _limit(x: torch.Tensor) -> torch.Tensor:
        return 0.985 * torch.tanh(x / 0.985)

    def _noise_index(self, t_syn: int, offset: torch.Tensor, device: torch.device) -> torch.Tensor:
        return (torch.arange(t_syn, device=device) * 7 + offset.reshape(1)) % 64

    def _synth_frames(
        self,
        f0_s: torch.Tensor,
        p_start: torch.Tensor,
        raw_r: torch.Tensor,
        h48: torch.Tensor,
        v_c: torch.Tensor,
        mcep_80: torch.Tensor,
        bap_80: torch.Tensor,
        idx: torch.Tensor,
    ) -> torch.Tensor:
        two_pi = 2.0 * math.pi
        # Deterministic micro-variation keyed by the frame index (both paths agree).
        mod = idx.to(f0_s.dtype)
        f0_mod = f0_s * (1.0 + self.jitter * torch.sin(mod * 1.7))
        omega = (two_pi / FS) * f0_mod.unsqueeze(-1)
        theta = p_start.unsqueeze(-1) + omega * self.win_n.view(1, 1, self.win_out)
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
        shim = 1.0 + self.shimmer * torch.sin(mod * 2.3).view(1, -1, 1)
        h_frames = ((num / denom) * v_scaled * shim) * self.w_sqrt.view(1, 1, self.win_out)
        xh = torch.fft.rfft(h_frames, n=self.win_out, dim=-1)
        xh_re, xh_im = xh.real, xh.imag

        # All-pass dispersion (cached cos/sin) and anti-buzz rolloff.
        xh_re, xh_im = (
            xh_re * self.disp_cos - xh_im * self.disp_sin,
            xh_re * self.disp_sin + xh_im * self.disp_cos,
        )
        xh_re = xh_re * self.buzz_rolloff
        xh_im = xh_im * self.buzz_rolloff

        aper = torch.clamp(torch.matmul(bap_80, self.bap_mat), 0.03, 1.0)
        # HNR from the acoustic evidence we already have: voiced + low aperiodicity.
        hnr = (v_c.unsqueeze(-1) * (1.0 - aper)).clamp(0.0, 1.0)
        harm_g = 0.5 + 0.5 * hnr
        noise_g = (1.0 - hnr) + self.breath_gain.clamp(min=0.0) * (1.0 - v_c.unsqueeze(-1))
        xh_re = xh_re * harm_g
        xh_im = xh_im * harm_g

        xn_re = self.noise_re[idx].unsqueeze(0)
        xn_im = self.noise_im[idx].unsqueeze(0)
        creak_g = 0.15 * torch.sigmoid(self.creak_head(h48)) * v_c.unsqueeze(-1)
        xh_re = xh_re + creak_g * self.creak_re[idx].unsqueeze(0)
        xh_im = xh_im + creak_g * self.creak_im[idx].unsqueeze(0)

        raw = self.head2(h48)
        nb = self.n_bins
        g_re_d, g_im_d, log_n_d = raw[:, :, :nb], raw[:, :, nb : 2 * nb], raw[:, :, 2 * nb :]

        mcep_proj = torch.matmul(mcep_80, self.phi_fused)
        log_env = torch.clamp(mcep_proj[:, :, :nb], -12.0, 6.0)
        phi_min = mcep_proj[:, :, nb:] * self.min_phase_scale
        gate = torch.sigmoid(
            (mcep_80[:, :, 0:1] - self.silence_gate_thresh) * self.silence_gate_slope
        )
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

        y_re = xh_re * g_re - xh_im * g_im + xn_re * n_mag
        y_im = xh_re * g_im + xh_im * g_re + xn_im * n_mag

        return torch.fft.irfft(torch.complex(y_re, y_im), n=self.win_out, dim=-1) * (
            self.w_sqrt.view(1, 1, self.win_out)
        )

    def _synth_frames_chunked(
        self,
        f0_s: torch.Tensor,
        p_start: torch.Tensor,
        raw_r: torch.Tensor,
        h48: torch.Tensor,
        v_c: torch.Tensor,
        mcep_80: torch.Tensor,
        bap_80: torch.Tensor,
        idx: torch.Tensor,
    ) -> torch.Tensor:
        t_syn = f0_s.shape[1]
        if t_syn <= SYNTH_CHUNK:
            return self._synth_frames(f0_s, p_start, raw_r, h48, v_c, mcep_80, bap_80, idx)
        outs = []
        for i in range(0, t_syn, SYNTH_CHUNK):
            sl = slice(i, min(t_syn, i + SYNTH_CHUNK))
            outs.append(
                self._synth_frames(
                    f0_s[:, sl], p_start[:, sl], raw_r[:, sl], h48[:, sl],
                    v_c[:, sl], mcep_80[:, sl], bap_80[:, sl], idx[sl],
                )
            )
        return torch.cat(outs, dim=1)

    def _check_film(self, voc_film: torch.Tensor, bsz: int) -> None:
        if voc_film.shape != (bsz, len(self.blocks), 2, self.dim):
            raise ValueError(
                f"voc_film must be {(bsz, len(self.blocks), 2, self.dim)}, got {tuple(voc_film.shape)}"
            )

    def forward(
        self,
        log_f0_80: torch.Tensor,
        v_80: torch.Tensor,
        mcep_80: torch.Tensor,
        bap_80: torch.Tensor,
        lat_80: torch.Tensor,
        energy_80: torch.Tensor,
        voc_film: torch.Tensor,
        mask: torch.Tensor | None = None,
        noise_offset: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, t_syn = log_f0_80.shape
        self._check_film(voc_film, bsz)
        if mcep_80.shape[-1] != self.n_mcep or bap_80.shape[-1] != self.n_bap:
            raise ValueError(
                f"expected {self.n_mcep} mcep / {self.n_bap} bap, got "
                f"{mcep_80.shape[-1]} / {bap_80.shape[-1]}"
            )
        v_c = torch.clamp(v_80, 0.0, 1.0)
        feat = torch.cat(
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
        if mask is not None:
            feat = feat * mask.unsqueeze(1)

        if noise_offset is None:
            noise_offset = (
                torch.randint(0, 64, (1,), device=log_f0_80.device)
                if self.training
                else torch.zeros(1, device=log_f0_80.device, dtype=torch.int64)
            )

        h = self.stem[1](self.stem[0](F.pad(feat, (self.stem_pad_left, self.la))))
        for bi, blk in enumerate(self.blocks):
            h = blk(h, voc_film[:, bi, 0].unsqueeze(-1), voc_film[:, bi, 1].unsqueeze(-1))
        h_norm_t = self.out_norm(h).transpose(1, 2)
        raw_r = self.tilt_head(h_norm_t)
        h48 = self.head_act(self.head0(h_norm_t))

        n_samples = t_syn * self.hop_out
        two_pi = 2.0 * math.pi
        f0_s = torch.exp(torch.clamp(log_f0_80, 3.85, 6.2))
        dphi = (two_pi / FS) * f0_s * self.hop_out
        dphi = dphi - two_pi * torch.floor(dphi / two_pi)
        p_end = torch.cumsum(dphi, dim=1)
        p_start = torch.cat(
            [torch.zeros((bsz, 1), device=log_f0_80.device, dtype=log_f0_80.dtype), p_end[:, :-1]],
            dim=1,
        )
        p_start = p_start - two_pi * torch.floor(p_start / two_pi)

        idx = self._noise_index(t_syn, noise_offset, log_f0_80.device)
        y_frames = self._synth_frames_chunked(f0_s, p_start, raw_r, h48, v_c, mcep_80, bap_80, idx)
        prev_tails = torch.cat(
            [
                torch.zeros((bsz, 1, self.ola_tail), device=log_f0_80.device, dtype=log_f0_80.dtype),
                y_frames[:, :-1, self.hop_out :],
            ],
            dim=1,
        )
        out = torch.cat(
            [y_frames[:, :, : self.ola_tail] + prev_tails, y_frames[:, :, self.ola_tail : self.hop_out]],
            dim=2,
        ).reshape(bsz, n_samples)
        if mask is not None:
            out = out * mask.repeat_interleave(self.hop_out, dim=-1)
        return self._limit(out)

    def forward_stream(
        self,
        log_f0_80: torch.Tensor,
        v_80: torch.Tensor,
        mcep_80: torch.Tensor,
        bap_80: torch.Tensor,
        lat_80: torch.Tensor,
        energy_80: torch.Tensor,
        voc_film: torch.Tensor,
        stem_buf: torch.Tensor,
        conv_buf: torch.Tensor,
        phase_state: torch.Tensor,
        ola_tail: torch.Tensor,
        noise_pos: torch.Tensor,
        next_x80: torch.Tensor,
        mask: torch.Tensor | None = None,
    ):
        bsz, t_syn = log_f0_80.shape
        self._check_film(voc_film, bsz)
        v_c = torch.clamp(v_80, 0.0, 1.0)
        feat = torch.cat(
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
        if mask is not None:
            feat = feat * mask.unsqueeze(1)

        s_cat = (
            torch.cat([stem_buf, feat], dim=2)
            if self.la == 0
            else torch.cat([stem_buf, feat, next_x80], dim=2)
        )
        keep = self.stem_pad_left + self.la
        end = -self.la if self.la > 0 else None
        new_stem_buf = s_cat[:, :, -keep:end] if keep > 0 else s_cat[:, :, :0]
        h = self.stem[1](self.stem[0](s_cat))

        new_bufs = []
        off = 0
        for bi, (blk, pad_l) in enumerate(zip(self.blocks, BLK_PADS)):
            h, nb = blk.forward_stream(
                h,
                conv_buf[:, :, off : off + pad_l],
                voc_film[:, bi, 0].unsqueeze(-1),
                voc_film[:, bi, 1].unsqueeze(-1),
            )
            new_bufs.append(nb)
            off += pad_l
        new_conv_buf = torch.cat(new_bufs, dim=2)

        h_norm_t = self.out_norm(h).transpose(1, 2)
        raw_r = self.tilt_head(h_norm_t)
        h48 = self.head_act(self.head0(h_norm_t))

        n_samples = t_syn * self.hop_out
        two_pi = 2.0 * math.pi
        f0_s = torch.exp(torch.clamp(log_f0_80, 3.85, 6.2))
        dphi = (two_pi / FS) * f0_s * self.hop_out
        dphi = dphi - two_pi * torch.floor(dphi / two_pi)
        p_end = phase_state.unsqueeze(1) + torch.cumsum(dphi, dim=1)
        p_start = torch.cat([phase_state.unsqueeze(1), p_end[:, :-1]], dim=1)
        p_start = p_start - two_pi * torch.floor(p_start / two_pi)
        new_phase = p_end[:, -1] - two_pi * torch.floor(p_end[:, -1] / two_pi)

        idx = self._noise_index(t_syn, noise_pos, log_f0_80.device)
        new_noise_pos = noise_pos + torch.tensor([t_syn], device=noise_pos.device, dtype=torch.int64)
        y_frames = self._synth_frames(f0_s, p_start, raw_r, h48, v_c, mcep_80, bap_80, idx)
        prev_tails = torch.cat([ola_tail.unsqueeze(1), y_frames[:, :-1, self.hop_out :]], dim=1)
        new_ola_tail = y_frames[:, -1, self.hop_out :]
        out = torch.cat(
            [y_frames[:, :, : self.ola_tail] + prev_tails, y_frames[:, :, self.ola_tail : self.hop_out]],
            dim=2,
        ).reshape(bsz, n_samples)
        if mask is not None:
            out = out * mask.repeat_interleave(self.hop_out, dim=-1)
        return (
            self._limit(out),
            new_stem_buf,
            new_conv_buf,
            new_phase,
            new_ola_tail,
            new_noise_pos,
        )
