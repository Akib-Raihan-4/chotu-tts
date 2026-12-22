"""Standalone ONNX Runtime inference for Chotu-TTS v0.4.

Loads a directory exported by ``training/export_onnx_v04.py``:
  - ``meta_v04.json``
  - ``encoder_v04.onnx``
  - ``decoder_v04.onnx``
  - optional ``vocoder_v04.onnx``
  - ``voices/spk_{i:03d}.bin`` (fp32) or ``.fp16.bin`` (fp16)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from chotu_tts.models.v04_ipa.prosody import split_prosody


def text_ipa_to_v04_inputs(
    ipa: str,
    vocab_path: str | Path = "data/vocab_v04.json",
    *,
    add_bos_eos: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert an eSpeak IPA string to ``(ids, stress, tone)`` int64 arrays.

    Uses ``split_prosody`` so stress marks attach to the following base phoneme
    and tone marks attach to the preceding base phoneme.
    """
    vocab = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
    pad_id = int(vocab.get("PAD", 2))
    bos_id = int(vocab.get("BOS", 0))
    eos_id = int(vocab.get("EOS", 1))

    base_ipa, stress, tone = split_prosody(ipa)
    ids = [int(vocab.get(ch, pad_id)) for ch in base_ipa]
    if add_bos_eos:
        ids = [bos_id, *ids, eos_id]
        stress = [0, *stress, 0]
        tone = [0, *tone, 0]

    return (
        np.asarray(ids, dtype=np.int64),
        np.asarray(stress, dtype=np.int64),
        np.asarray(tone, dtype=np.int64),
    )


def _expand_encoder_outputs(
    enc_1: np.ndarray, durs_1: np.ndarray, frame_offset: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """NumPy equivalent of ``ChotuV04Predictor.build_expansion_single``."""
    durs_i = np.clip(np.asarray(durs_1, dtype=np.int64), 1, None)
    t_len = int(durs_i.sum())
    idx = np.repeat(np.arange(durs_i.shape[0], dtype=np.int64), durs_i)
    exp_enc = enc_1[:, idx, :]

    starts = np.cumsum(durs_i) - durs_i
    j_within = np.arange(t_len, dtype=np.float32) - starts[idx].astype(np.float32)
    dur_f = durs_i[idx].astype(np.float32)
    frac = np.where(
        dur_f > 1.0,
        j_within / np.clip(dur_f - 1.0, 1.0, None),
        np.full_like(dur_f, 0.5),
    )
    pos_start = np.clip(j_within, None, 10.0) / 10.0
    pos_end = np.clip(dur_f - 1.0 - j_within, None, 10.0) / 10.0
    log_dur = np.log(dur_f)
    t_abs = np.arange(t_len, dtype=np.float32) + float(frame_offset)
    stream_pos = np.tanh(t_abs / 300.0)
    pos_feats = np.stack(
        [frac, frac * frac, pos_start, pos_end, log_dur, stream_pos], axis=-1
    )[None, :, :].astype(np.float32)
    return exp_enc.astype(np.float32), pos_feats


class ChotuV04OnnxSession:
    """Standalone ONNX Runtime inference session for Chotu-TTS v0.4."""

    def __init__(
        self,
        out_dir: str | Path,
        providers: list[str] | None = None,
    ) -> None:
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "ONNX inference requires 'onnxruntime'. Install it with: uv pip install onnxruntime"
            ) from exc

        self.out_dir = Path(out_dir)
        meta_path = self.out_dir / "meta_v04.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing v0.4 metadata file: {meta_path}")
        self.meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))

        self.voice_floats = int(self.meta["voice_floats"])
        self.sample_rate = int(self.meta.get("sample_rate", 24000))
        self.frame_rate_hz = int(self.meta.get("frame_rate_hz", 80))
        self.pad_id = int(self.meta.get("pad_id", 2))
        self.num_speakers = int(self.meta.get("num_speakers", 0))

        files = self.meta.get("files") or {}
        enc_name = files.get("encoder") or "encoder_v04.onnx"
        dec_name = files.get("decoder") or "decoder_v04.onnx"
        voc_name = files.get("vocoder") or "vocoder_v04.onnx"

        prov = providers if providers is not None else ["CPUExecutionProvider"]
        self.enc_sess = ort.InferenceSession(str(self.out_dir / enc_name), providers=prov)
        self.dec_sess = ort.InferenceSession(str(self.out_dir / dec_name), providers=prov)

        voc_path = self.out_dir / voc_name
        self.voc_sess = (
            ort.InferenceSession(str(voc_path), providers=prov) if voc_path.is_file() else None
        )

    def load_voice(self, path_or_idx: str | Path | int | np.ndarray) -> np.ndarray:
        """Load a voice vector as 1D float32 ``[voice_floats]``.

        Supports:
          - integer speaker index (loads ``voices/spk_{idx:03d}.bin``, falling back to ``.fp16.bin``)
          - path to raw ``.bin`` / ``.fp16.bin`` (auto-detects fp32 vs fp16 by exact byte size)
          - path to ``.npy``
          - an existing ``np.ndarray``
        """
        if isinstance(path_or_idx, np.ndarray):
            vec = path_or_idx.astype(np.float32, copy=False).reshape(-1)
            if vec.shape[0] != self.voice_floats:
                raise ValueError(
                    f"Voice array has {vec.shape[0]} floats, expected {self.voice_floats}"
                )
            return vec

        if isinstance(path_or_idx, int) and not isinstance(path_or_idx, bool):
            voices_dir = self.out_dir / (self.meta.get("files", {}).get("voices_dir") or "voices")
            p32 = voices_dir / f"spk_{path_or_idx:03d}.bin"
            p16 = voices_dir / f"spk_{path_or_idx:03d}.fp16.bin"
            if p32.is_file():
                path = p32
            elif p16.is_file():
                path = p16
            else:
                raise FileNotFoundError(f"Voice file not found for speaker {path_or_idx}: {p32}")
        else:
            path = Path(path_or_idx)
            if not path.is_file():
                raise FileNotFoundError(f"Voice file not found: {path}")

        if path.suffix.lower() == ".npy":
            vec = np.load(path).astype(np.float32, copy=False).reshape(-1)
            if vec.shape[0] != self.voice_floats:
                raise ValueError(
                    f"Voice file {path} has {vec.shape[0]} floats, expected {self.voice_floats}"
                )
            return vec

        raw = path.read_bytes()
        expected_fp32 = self.voice_floats * 4
        expected_fp16 = self.voice_floats * 2
        if len(raw) == expected_fp32:
            return np.frombuffer(raw, dtype="<f4").copy()
        if len(raw) == expected_fp16:
            return np.frombuffer(raw, dtype="<f2").astype(np.float32)
        raise ValueError(
            f"Voice file {path} has {len(raw)} bytes; expected {expected_fp32} (fp32) "
            f"or {expected_fp16} (fp16) for voice_floats={self.voice_floats}"
        )

    def synthesize_features(
        self,
        ids: np.ndarray | list[int],
        stress: np.ndarray | list[int] | None = None,
        tone: np.ndarray | list[int] | None = None,
        voice: str | Path | int | np.ndarray = 0,
        speed: float = 1.0,
    ) -> dict[str, np.ndarray]:
        """Run encoder + duration expansion + decoder and return acoustic feature dict."""
        ids_arr = np.asarray(ids, dtype=np.int64)
        if ids_arr.ndim == 1:
            ids_arr = ids_arr[None, :]
        if ids_arr.ndim != 2 or ids_arr.shape[0] != 1:
            raise ValueError(f"ids must have shape [P] or [1, P], got {ids_arr.shape}")
        p_len = ids_arr.shape[1]
        if p_len == 0:
            raise ValueError("ids must be non-empty")

        speed_f = float(speed)
        if not np.isfinite(speed_f) or speed_f <= 0.0:
            raise ValueError(f"speed must be positive and finite, got {speed}")

        if stress is None:
            stress_arr = np.zeros((1, p_len), dtype=np.int64)
        else:
            stress_arr = np.asarray(stress, dtype=np.int64).reshape(-1)
            if stress_arr.shape[0] != p_len:
                raise ValueError(f"stress length {stress_arr.shape[0]} does not match ids length {p_len}")
            stress_arr = stress_arr[None, :]
        if tone is None:
            tone_arr = np.zeros((1, p_len), dtype=np.int64)
        else:
            tone_arr = np.asarray(tone, dtype=np.int64).reshape(-1)
            if tone_arr.shape[0] != p_len:
                raise ValueError(f"tone length {tone_arr.shape[0]} does not match ids length {p_len}")
            tone_arr = tone_arr[None, :]

        p_mask = np.ones((1, p_len), dtype=np.float32)
        voice_vec = self.load_voice(voice)[None, :]

        enc, log_dur = self.enc_sess.run(
            None,
            {
                "ids": ids_arr,
                "stress": stress_arr,
                "tone": tone_arr,
                "p_mask": p_mask,
                "voice_vec": voice_vec,
            },
        )

        raw_durs = np.exp(np.clip(log_dur[0], 0.0, 4.5)) / speed_f
        durs = np.clip(np.rint(raw_durs), 1.0, None).astype(np.int64)

        exp_enc, pos_feats = _expand_encoder_outputs(enc, durs)
        t_len = exp_enc.shape[1]
        f_mask = np.ones((1, t_len), dtype=np.float32)

        lf0, voi, mcep, bap, latent, energy = self.dec_sess.run(
            None,
            {
                "exp_enc": exp_enc,
                "pos": pos_feats,
                "f_mask": f_mask,
                "voice_vec": voice_vec,
            },
        )
        return {
            "log_dur": log_dur,
            "durs": durs,
            "lf0": lf0,
            "voi": voi,
            "mcep": mcep,
            "bap": bap,
            "latent": latent,
            "energy": energy,
        }

    def synthesize(
        self,
        ids: np.ndarray | list[int],
        stress: np.ndarray | list[int] | None = None,
        tone: np.ndarray | list[int] | None = None,
        voice: str | Path | int | np.ndarray = 0,
        speed: float = 1.0,
    ) -> tuple[np.ndarray, int]:
        """Run full v0.4 synthesis (encoder -> decoder -> vocoder) and return ``(wav, sr)``."""
        if self.voc_sess is None:
            raise RuntimeError(
                f"No vocoder_v04.onnx found in {self.out_dir}. "
                "Re-export with --vocoder-ckpt or use synthesize_features()."
            )
        feats_dict = self.synthesize_features(ids, stress=stress, tone=tone, voice=voice, speed=speed)
        feats = np.concatenate(
            [
                feats_dict["lf0"][..., None],
                feats_dict["voi"][..., None],
                feats_dict["mcep"],
                feats_dict["bap"],
                feats_dict["latent"],
                feats_dict["energy"][..., None],
            ],
            axis=-1,
        ).astype(np.float32)
        voice_vec = self.load_voice(voice)[None, :]
        wav = self.voc_sess.run(None, {"feats": feats, "voice_vec": voice_vec})[0]
        return wav[0], self.sample_rate
