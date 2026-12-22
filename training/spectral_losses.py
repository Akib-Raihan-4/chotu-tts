"""Spectral training losses for v0.4: multi-scale STFT + mel spectrogram."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _hz_to_mel(hz: torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(
    sample_rate: int, n_fft: int, n_mels: int = 80, fmin: float = 0.0, fmax: float | None = None
) -> torch.Tensor:
    """Slaney-normalized triangular mel filterbank, [n_mels, n_fft // 2 + 1]."""
    fmax = sample_rate / 2.0 if fmax is None else fmax
    mels = torch.linspace(_hz_to_mel(torch.tensor(fmin)), _hz_to_mel(torch.tensor(fmax)), n_mels + 2)
    hz = _mel_to_hz(mels)
    bins = torch.floor((n_fft + 1) * hz / sample_rate).long().clamp(0, n_fft // 2)
    fb = torch.zeros(n_mels, n_fft // 2 + 1)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        for k in range(int(left), int(center)):
            fb[m - 1, k] = (k - left) / max(int(center - left), 1)
        for k in range(int(center), int(right)):
            fb[m - 1, k] = (right - k) / max(int(right - center), 1)
    # Slaney area normalization
    fb = fb * (2.0 / (hz[2 : n_mels + 2] - hz[:n_mels])).unsqueeze(1)
    return fb


class MelSpectrogramLoss(nn.Module):
    """Log-mel L1 loss between two waveforms."""

    def __init__(
        self,
        sample_rate: int = 24000,
        n_fft: int = 1024,
        hop_length: int = 256,
        n_mels: int = 80,
        fmin: float = 0.0,
        fmax: float | None = None,
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.register_buffer("window", torch.hann_window(n_fft))
        self.register_buffer("fb", mel_filterbank(sample_rate, n_fft, n_mels, fmin, fmax))

    def _mel(self, wav: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=wav.device.type, enabled=False):
            w = wav.float()
            spec = torch.stft(
                w,
                self.n_fft,
                hop_length=self.hop_length,
                win_length=self.n_fft,
                window=self.window.float(),
                return_complex=True,
            ).abs()
            return (self.fb.float() @ spec).clamp(min=1e-5)

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if mask is not None:
            pred, target = pred * mask, target * mask
        return F.l1_loss(torch.log(self._mel(pred)), torch.log(self._mel(target)))


class MultiScaleSTFTLoss(nn.Module):
    """Spectral-convergence + log-magnitude L1 over several FFT sizes."""

    def __init__(
        self,
        fft_sizes: tuple[int, ...] = (512, 1024, 2048),
        hop_ratio: float = 0.25,
        eps: float = 1e-7,
    ) -> None:
        super().__init__()
        self.fft_sizes = tuple(fft_sizes)
        self.hop_ratio = hop_ratio
        self.eps = eps
        for n_fft in self.fft_sizes:
            self.register_buffer(f"window_{n_fft}", torch.hann_window(n_fft))

    def _stft_mag(self, wav: torch.Tensor, n_fft: int) -> torch.Tensor:
        hop = max(1, int(n_fft * self.hop_ratio))
        with torch.amp.autocast(device_type=wav.device.type, enabled=False):
            w = wav.float()
            spec = torch.stft(
                w,
                n_fft,
                hop_length=hop,
                win_length=n_fft,
                window=getattr(self, f"window_{n_fft}").float(),
                return_complex=True,
            )
            return spec.abs().clamp(min=self.eps)

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if mask is not None:
            pred, target = pred * mask, target * mask
        loss = pred.new_zeros((), dtype=torch.float32)
        for n_fft in self.fft_sizes:
            p = self._stft_mag(pred, n_fft)
            t = self._stft_mag(target, n_fft)
            sc = torch.linalg.norm(t - p) / torch.linalg.norm(t)
            log_mag = F.l1_loss(torch.log(p), torch.log(t))
            loss = loss + sc + log_mag
        return loss / len(self.fft_sizes)
