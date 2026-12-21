"""Chotu-TTS v0.4 DSP neural vocoder (native 80 Hz, hop 300 @ 24 kHz).

Same ConvNeXt + harmonic glottal source as v0.3, but the per-block FiLM
scales/shifts are supplied directly (stored per voice) instead of being
predicted from a speaker vector by an MLP.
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


def make_bap_matrix(n_bins: int = N_BINS, fs: int = FS) -> np.ndarray:
    edges = (0.0, 1000.0, 2000.0, 4000.0, 8000.0, fs / 2.0)
    freqs = np.linspace(0.0, fs / 2.0, n_bins, dtype=np.float64)
    centers = np.array([0.5 * (edges[i] + edges[i + 1]) for i in range(N_BAP)], dtype=np.float64)
    mat = np.zeros((N_BAP, n_bins), dtype=np.float64)
    for i in range(N_BAP):
        left = centers[i - 1] if i > 0 else -1.0
        mid = centers[i]
        right = centers[i + 1] if i + 1 < N_BAP else fs
        up = np.ones(n_bins) if i == 0 else np.clip((freqs - left) / max(mid - left, 1e-8), 0.0, 1.0)
        dn = (
            np.ones(n_bins)
            if i == N_BAP - 1
            else np.clip((right - freqs) / max(right - mid, 1e-8), 0.0, 1.0)
        )
        mat[i] = np.minimum(up, dn)
    mat = mat / np.maximum(mat.sum(axis=0, keepdims=True), 1e-8)
    return mat.astype(np.float32)


class ChannelNorm1d(nn.Module):
    """ONNX-friendly LayerNorm over the channel dim of [B, C, T]."""

    def __init__(self, channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=1, keepdim=True)
        return (x - mean) * torch.rsqrt(var + self.eps) * self.weight + self.bias


class CausalConvNeXt1dBlockFiLM(nn.Module):
    def __init__(self, dim: int, mid_dim: int, kernel_size: int = 7, dilation: int = 1) -> None:
        super().__init__()
        self.pad_left = (kernel_size - 1) * dilation
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, dilation=dilation, groups=dim)
        self.norm = ChannelNorm1d(dim)
        self.pw1 = nn.Conv1d(dim, mid_dim, kernel_size=1)
        self.pw2 = nn.Conv1d(mid_dim, dim, kernel_size=1)

    def forward(self, x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
        h = self.dwconv(F.pad(x, (self.pad_left, 0)))
        h = self.norm(h) * (1.0 + scale) + shift
        h_t = h.transpose(1, 2)
        h_t = F.silu(F.linear(h_t, self.pw1.weight.squeeze(-1), self.pw1.bias))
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
        h_t = F.silu(F.linear(h_t, self.pw1.weight.squeeze(-1), self.pw1.bias))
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
        self.la = int(c.get("lookahead", 1))
        self.silence_gate_thresh = float(c.get("silence_gate_thresh", -9.0))
        self.silence_gate_slope = float(c.get("silence_gate_slope", 1.5))

        self.in_dim = 1 + 1 + N_MCEP + N_BAP + self.latent_dim + 1  # 88
        self.stem_pad_left = 4 - self.la
        self.stem = nn.Sequential(
            nn.Conv1d(self.in_dim, self.dim, kernel_size=5, padding=0),
            ChannelNorm1d(self.dim),
        )
        self.blocks = nn.ModuleList(
            [
                CausalConvNeXt1dBlockFiLM(self.dim, self.mid_dim, kernel_size=7, dilation=d)
                for d in BLK_DILATIONS
            ]
        )
        self.out_norm = ChannelNorm1d(self.dim)
        self.head0 = nn.Linear(self.dim, self.head_mid)

        self.hop_out = HOP_80HZ
        self.win_out = WIN_OUT
        self.ola_tail = OLA_TAIL
        self.n_bins = N_BINS

        self.head2 = nn.Linear(self.head_mid, 3 * self.n_bins)
        self.tilt_head = nn.Linear(self.dim, 1)
        self.creak_head = nn.Linear(self.head_mid, 1)
        self.hnr_head = nn.Linear(self.head_mid, 1)
        self.min_phase_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.disp_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

        w = np.ones(self.win_out, dtype=np.float32)
        ov = self.ola_tail
        ramp = 0.5 * (1.0 - np.cos(np.pi * (np.arange(ov, dtype=np.float32) + 0.5) / ov))
        w[:ov] = ramp
        w[-ov:] = ramp[::-1]
        w_sqrt = np.sqrt(w).astype(np.float32)

        phi_syn = make_mel_basis(self.n_bins, N_MCEP, FS)
        phi_min = make_phi_min(phi_syn, self.win_out)
        phi_fused = np.concatenate([phi_syn, phi_min], axis=1).astype(np.float32)
        bap_mat = make_bap_matrix(self.n_bins, FS)

        self.register_buffer("w_sqrt", torch.from_numpy(w_sqrt))
        self.register_buffer("win_n", torch.arange(self.win_out, dtype=torch.float32))
        self.register_buffer("phi_fused", torch.from_numpy(phi_fused))
        self.register_buffer("bap_mat", torch.from_numpy(bap_mat))
        # Fixed quadratic phase dispersion (radians per FFT bin).
        kb = np.arange(self.n_bins, dtype=np.float32) / max(self.n_bins - 1, 1)
        self.register_buffer("disp_phase", torch.from_numpy((-0.5 * np.pi * kb * kb).astype(np.float32)))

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
            "lookahead": self.la,
            "blocks": len(self.blocks),
            "silence_gate_thresh": self.silence_gate_thresh,
            "silence_gate_slope": self.silence_gate_slope,
        }

    def init_states(self, batch_size: int = 1, device: torch.device | None = None):
        dev = device or self.w_sqrt.device
        stem_buf = torch.zeros((batch_size, self.in_dim, self.stem_pad_left), device=dev)
        conv_buf = torch.zeros((batch_size, self.dim, CONV_BUF_LEN), device=dev)
        phase_state = torch.zeros((batch_size,), device=dev)
        ola_tail = torch.zeros((batch_size, self.ola_tail), device=dev)
        noise_pos = torch.zeros((1,), device=dev, dtype=torch.int64)
        return stem_buf, conv_buf, phase_state, ola_tail, noise_pos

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
        omega = (two_pi / FS) * f0_s.unsqueeze(-1)
        theta = p_start.unsqueeze(-1) + omega * self.win_n.view(1, 1, self.win_out)
        k_nyq = torch.clamp(torch.floor((0.45 * FS) / f0_s), min=1.0).unsqueeze(-1)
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
        h_frames = ((num / denom) * v_scaled) * self.w_sqrt.view(1, 1, self.win_out)
        xh = torch.fft.rfft(h_frames, n=self.win_out, dim=-1)
        xh_re, xh_im = xh.real, xh.imag

        # Phase dispersion + harmonic-to-noise ratio head.
        hnr = torch.sigmoid(self.hnr_head(h48))  # [B, T, 1]
        dp = self.disp_phase.view(1, 1, -1) * self.disp_scale
        cp_d, sp_d = torch.cos(dp), torch.sin(dp)
        xh_re, xh_im = xh_re * cp_d - xh_im * sp_d, xh_re * sp_d + xh_im * cp_d
        harm_g = 0.5 + 0.5 * hnr
        noise_g = 1.0 - hnr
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

        aper = torch.clamp(torch.matmul(bap_80, self.bap_mat), 0.03, 1.0)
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

    def forward(
        self,
        log_f0_80: torch.Tensor,
        v_80: torch.Tensor,
        mcep_80: torch.Tensor,
        bap_80: torch.Tensor,
        lat_80: torch.Tensor,
        energy_80: torch.Tensor,
        voc_film: torch.Tensor,
    ) -> torch.Tensor:
        bsz, t_syn = log_f0_80.shape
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

        h = self.stem[1](self.stem[0](F.pad(feat, (self.stem_pad_left, self.la))))
        for bi, blk in enumerate(self.blocks):
            h = blk(h, voc_film[:, bi, 0].unsqueeze(-1), voc_film[:, bi, 1].unsqueeze(-1))
        h_norm_t = self.out_norm(h).transpose(1, 2)
        raw_r = self.tilt_head(h_norm_t)
        h48 = F.gelu(self.head0(h_norm_t))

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

        idx = (torch.arange(t_syn, device=log_f0_80.device) * 7) % 64
        y_frames = self._synth_frames(f0_s, p_start, raw_r, h48, v_c, mcep_80, bap_80, idx)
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
        return torch.clamp(out, -0.99, 0.99)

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
    ):
        bsz, t_syn = log_f0_80.shape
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

        s_cat = torch.cat([stem_buf, feat, next_x80], dim=2)
        new_stem_buf = s_cat[:, :, -(self.stem_pad_left + self.la) : -self.la]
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
        h48 = F.gelu(self.head0(h_norm_t))

        n_samples = t_syn * self.hop_out
        two_pi = 2.0 * math.pi
        f0_s = torch.exp(torch.clamp(log_f0_80, 3.85, 6.2))
        dphi = (two_pi / FS) * f0_s * self.hop_out
        dphi = dphi - two_pi * torch.floor(dphi / two_pi)
        p_end = phase_state.unsqueeze(1) + torch.cumsum(dphi, dim=1)
        p_start = torch.cat([phase_state.unsqueeze(1), p_end[:, :-1]], dim=1)
        p_start = p_start - two_pi * torch.floor(p_start / two_pi)
        new_phase = p_end[:, -1] - two_pi * torch.floor(p_end[:, -1] / two_pi)

        base_idx = (
            noise_pos[0] + torch.arange(t_syn, device=log_f0_80.device, dtype=torch.long)
        ) * 7
        idx = base_idx % 64
        new_noise_pos = noise_pos + torch.tensor([t_syn], device=noise_pos.device, dtype=torch.int64)
        y_frames = self._synth_frames(f0_s, p_start, raw_r, h48, v_c, mcep_80, bap_80, idx)
        prev_tails = torch.cat([ola_tail.unsqueeze(1), y_frames[:, :-1, self.hop_out :]], dim=1)
        new_ola_tail = y_frames[:, -1, self.hop_out :]
        out = torch.cat(
            [y_frames[:, :, : self.ola_tail] + prev_tails, y_frames[:, :, self.ola_tail : self.hop_out]],
            dim=2,
        ).reshape(bsz, n_samples)
        return (
            torch.clamp(out, -0.99, 0.99),
            new_stem_buf,
            new_conv_buf,
            new_phase,
            new_ola_tail,
            new_noise_pos,
        )
