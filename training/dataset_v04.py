"""Standalone manifest-backed dataset & batch builder for Chotu-TTS v0.4.

Differences from v0.3 (`training/dataset.py`):
  * ``PAD_ID = 2`` (read from ``data/vocab_v04.json``, fallback ``2``).
  * Loads optional ``stress`` and ``tone`` arrays (defaulting to zeros) and
    optional ``latent`` frame features.
  * Streaming float64 feature normalization stats (``count/sum/sum_sq``) with
    no full-dataset RAM concatenation.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from training.dataset import HOP_80HZ, N_POS_FEAT, frame_positions, load_manifest

_VOCAB_V04_PATH = Path(__file__).resolve().parent.parent / "data" / "vocab_v04.json"


def _load_pad_id(vocab_path: Path = _VOCAB_V04_PATH, default: int = 2) -> int:
    if vocab_path.is_file():
        with vocab_path.open("r", encoding="utf-8") as f:
            vocab = json.load(f)
        if "PAD" in vocab:
            return int(vocab["PAD"])
    return default


PAD_ID = _load_pad_id()
SAMPLE_RATE = 24000


@dataclass
class SampleV04:
    ids: np.ndarray
    spk_id: int
    durs: np.ndarray
    mcep: np.ndarray
    bap: np.ndarray
    log_f0: np.ndarray
    voicing: np.ndarray
    energy: np.ndarray
    stress: np.ndarray
    tone: np.ndarray
    latent: np.ndarray | None = None

    @property
    def frames(self) -> int:
        n = min(len(self.mcep), len(self.bap), len(self.log_f0), len(self.energy), len(self.voicing))
        if self.latent is not None:
            n = min(n, len(self.latent))
        return int(n)


def load_sample_v04(row: dict[str, Any]) -> SampleV04:
    feat_path = row.get("feat_path")
    if not feat_path:
        raise ValueError(
            f"Manifest row {row.get('id')!r} has no 'feat_path'. "
            "Run feature extraction first."
        )
    with np.load(feat_path) as z:
        ids = np.asarray(z["ids"], dtype=np.int64)
        stress = (
            np.asarray(z["stress"], dtype=np.int64)
            if "stress" in z
            else np.zeros_like(ids, dtype=np.int64)
        )
        tone = (
            np.asarray(z["tone"], dtype=np.int64)
            if "tone" in z
            else np.zeros_like(ids, dtype=np.int64)
        )
        latent = np.asarray(z["latent"], dtype=np.float32) if "latent" in z else None
        return SampleV04(
            ids=ids,
            spk_id=int(np.asarray(z["spk_id"]).item()) if "spk_id" in z else int(row.get("spk_id") or 0),
            durs=np.asarray(z["durs"], dtype=np.int64),
            mcep=np.asarray(z["mcep"], dtype=np.float32),
            bap=np.asarray(z["bap"], dtype=np.float32),
            log_f0=np.asarray(z["log_f0"], dtype=np.float32),
            voicing=np.asarray(z["voicing"], dtype=np.float32),
            energy=np.asarray(z["energy"], dtype=np.float32),
            stress=stress,
            tone=tone,
            latent=latent,
        )


def infer_num_speakers(rows: list[dict[str, Any]], default: int = 1) -> int:
    """Return ``max(spk_id) + 1`` across manifest rows.

    Reads ``spk_id`` from row metadata when present and not ``None``; otherwise
    peeks inside the row's ``feat_path`` ``.npz`` file.
    """
    if not rows:
        return default
    max_id = -1
    for r in rows:
        if r.get("spk_id") is not None:
            spk = int(r["spk_id"])
        else:
            feat_path = r.get("feat_path")
            spk = 0
            if feat_path:
                with np.load(feat_path) as z:
                    if "spk_id" in z:
                        spk = int(np.asarray(z["spk_id"]).item())
        if spk > max_id:
            max_id = spk
    return max(default, max_id + 1)


def build_batch_v04(
    rows: list[dict[str, Any]],
    crop_frames: int,
    rng: np.random.Generator,
    pad_id: int = PAD_ID,
) -> dict[str, torch.Tensor]:
    samples = [load_sample_v04(r) for r in rows]
    bsz = len(samples)
    max_p = max(len(s.ids) for s in samples)

    ids = torch.full((bsz, max_p), pad_id, dtype=torch.long)
    stress = torch.zeros((bsz, max_p), dtype=torch.long)
    tone = torch.zeros((bsz, max_p), dtype=torch.long)
    p_mask = torch.zeros((bsz, max_p), dtype=torch.float32)
    durs_t = torch.ones((bsz, max_p), dtype=torch.float32)
    spk = torch.zeros((bsz,), dtype=torch.long)

    p2f = torch.zeros((bsz, crop_frames), dtype=torch.long)
    pos = torch.zeros((bsz, crop_frames, N_POS_FEAT), dtype=torch.float32)
    f_mask = torch.zeros((bsz, crop_frames), dtype=torch.float32)
    starts = torch.zeros((bsz,), dtype=torch.long)
    mcep = torch.zeros((bsz, crop_frames, samples[0].mcep.shape[-1]), dtype=torch.float32)
    bap = torch.ones((bsz, crop_frames, samples[0].bap.shape[-1]), dtype=torch.float32)
    lf0 = torch.zeros((bsz, crop_frames), dtype=torch.float32)
    voi = torch.zeros((bsz, crop_frames), dtype=torch.float32)
    energy = torch.zeros((bsz, crop_frames), dtype=torch.float32)

    latent_dim = next((s.latent.shape[-1] for s in samples if s.latent is not None), None)
    latent = (
        torch.zeros((bsz, crop_frames, latent_dim), dtype=torch.float32)
        if latent_dim is not None
        else None
    )

    for bi, s in enumerate(samples):
        p_len = len(s.ids)
        ids[bi, :p_len] = torch.from_numpy(s.ids)
        stress[bi, :p_len] = torch.from_numpy(s.stress[:p_len])
        tone[bi, :p_len] = torch.from_numpy(s.tone[:p_len])
        p_mask[bi, :p_len] = 1.0
        durs_t[bi, :p_len] = torch.from_numpy(s.durs.astype(np.float32))
        spk[bi] = s.spk_id

        t_len = s.frames
        start = int(rng.integers(0, max(1, t_len - crop_frames + 1))) if t_len > crop_frames else 0
        starts[bi] = start
        avail = min(crop_frames, max(0, t_len - start))
        if avail <= 0:
            continue
        phon, pos_f = frame_positions(s.durs, start, avail)
        p2f[bi, :avail] = torch.from_numpy(phon)
        pos[bi, :avail] = torch.from_numpy(pos_f)
        f_mask[bi, :avail] = 1.0
        mcep[bi, :avail] = torch.from_numpy(s.mcep[start : start + avail])
        bap[bi, :avail] = torch.from_numpy(s.bap[start : start + avail])
        lf0[bi, :avail] = torch.from_numpy(s.log_f0[start : start + avail])
        voi[bi, :avail] = torch.from_numpy(s.voicing[start : start + avail])
        energy[bi, :avail] = torch.from_numpy(s.energy[start : start + avail])
        if latent is not None and s.latent is not None:
            latent[bi, :avail] = torch.from_numpy(s.latent[start : start + avail])

    batch: dict[str, torch.Tensor] = {
        "ids": ids,
        "stress": stress,
        "tone": tone,
        "p_mask": p_mask,
        "durs": durs_t,
        "spk": spk,
        "p2f": p2f,
        "pos": pos,
        "f_mask": f_mask,
        "mcep": mcep,
        "bap": bap,
        "lf0": lf0,
        "voi": voi,
        "energy": energy,
        "starts": starts,
    }
    if latent is not None:
        batch["latent"] = latent
    return batch


def build_vocoder_batch_v04(
    rows: list[dict[str, Any]],
    crop_frames: int,
    rng: np.random.Generator,
    n_latent: int = 32,
    pad_id: int = PAD_ID,
) -> dict[str, torch.Tensor]:
    """Build a vocoder batch with cropped 24 kHz ground-truth waveforms aligned to features."""
    import soundfile as sf

    batch = build_batch_v04(rows, crop_frames, rng, pad_id=pad_id)
    bsz = len(rows)
    if "latent" not in batch:
        batch["latent"] = torch.zeros((bsz, crop_frames, n_latent), dtype=torch.float32)

    max_len = crop_frames * HOP_80HZ
    starts = batch["starts"]
    wavs: list[np.ndarray] = []
    for bi, row in enumerate(rows):
        audio_path = row.get("audio_path")
        if not audio_path:
            raise ValueError(
                f"Manifest row {row.get('id')!r} has no 'audio_path' (needed for vocoder training)."
            )
        wav, sr = sf.read(str(audio_path), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if sr != SAMPLE_RATE:
            raise ValueError(f"{audio_path}: expected {SAMPLE_RATE} Hz, got {sr}")
        s = int(starts[bi]) * HOP_80HZ
        wav = wav[s : s + max_len]
        if len(wav) < max_len:
            wav = np.pad(wav, (0, max_len - len(wav)))
        wavs.append(wav.astype(np.float32))
    batch["wav"] = torch.from_numpy(np.stack(wavs))
    return batch


class RunningStats:
    """Streaming float64 mean/std accumulator using count/sum/sum_sq."""

    def __init__(self) -> None:
        self.count: int = 0
        self.sum: np.ndarray | None = None
        self.sum_sq: np.ndarray | None = None

    def update(self, x: np.ndarray) -> None:
        arr = np.asarray(x, dtype=np.float64)
        if arr.size == 0:
            return
        if arr.ndim == 1:
            n = int(arr.shape[0])
            s = np.asarray(arr.sum(), dtype=np.float64)
            sq = np.asarray((arr * arr).sum(), dtype=np.float64)
        else:
            n = int(arr.shape[0])
            s = arr.sum(axis=0, dtype=np.float64)
            sq = (arr * arr).sum(axis=0, dtype=np.float64)
        if self.sum is None:
            self.sum = np.zeros_like(s, dtype=np.float64)
            self.sum_sq = np.zeros_like(sq, dtype=np.float64)
        self.count += n
        self.sum += s
        self.sum_sq += sq

    def finalize(self, min_std: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
        if self.count == 0 or self.sum is None or self.sum_sq is None:
            raise ValueError("Cannot finalize empty RunningStats")
        mean = self.sum / float(self.count)
        var = np.maximum(self.sum_sq / float(self.count) - mean * mean, 0.0)
        std = np.maximum(np.sqrt(var), min_std)
        return mean.astype(np.float32), std.astype(np.float32)


def compute_feature_stats(
    rows: list[dict[str, Any]],
    min_std: float = 1e-3,
) -> dict[str, Any]:
    """Stream over manifest rows to compute mcep and voiced log_f0 mean/std in float64."""
    mcep_stats = RunningStats()
    lf0_stats = RunningStats()
    for r in rows:
        s = load_sample_v04(r)
        if len(s.mcep):
            mcep_stats.update(s.mcep)
        if len(s.log_f0):
            v = s.log_f0[s.voicing > 0.5]
            if len(v):
                lf0_stats.update(v)
    out: dict[str, Any] = {
        "mcep_count": mcep_stats.count,
        "lf0_count": lf0_stats.count,
    }
    if mcep_stats.count > 0:
        out["mcep_mean"], out["mcep_std"] = mcep_stats.finalize(min_std=min_std)
    if lf0_stats.count > 0:
        out["lf0_mean"], out["lf0_std"] = lf0_stats.finalize(min_std=min_std)
    return out


__all__ = [
    "HOP_80HZ",
    "N_POS_FEAT",
    "PAD_ID",
    "SAMPLE_RATE",
    "RunningStats",
    "SampleV04",
    "build_batch_v04",
    "build_vocoder_batch_v04",
    "compute_feature_stats",
    "frame_positions",
    "infer_num_speakers",
    "load_manifest",
    "load_sample_v04",
]
