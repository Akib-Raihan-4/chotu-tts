"""Unit tests for v0.4 dataset, AMP-safe spectral losses, and trainers."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from training import dataset_v04, train_v04, train_vocoder_v04
from training.spectral_losses import MelSpectrogramLoss, MultiScaleSTFTLoss


def _make_tiny_dataset(tmp_path: Path, n_samples: int = 3, with_prosody: bool = False) -> tuple[Path, list[dict]]:
    rng = np.random.default_rng(42)
    rows = []
    manifest_path = tmp_path / "manifest.jsonl"
    for i in range(n_samples):
        durs = np.array([3, 4, 3, 2], dtype=np.int64)
        t_len = int(durs.sum())
        ids = np.array([65 + i, 66, 67, 68], dtype=np.int64)
        spk_id = i % 2
        payload: dict[str, np.ndarray] = {
            "ids": ids,
            "spk_id": np.asarray(spk_id, dtype=np.int64),
            "durs": durs,
            "mcep": rng.standard_normal((t_len, 48)).astype(np.float32),
            "bap": rng.uniform(0.05, 0.95, size=(t_len, 5)).astype(np.float32),
            "log_f0": rng.uniform(4.5, 5.5, size=(t_len,)).astype(np.float32),
            "voicing": (rng.uniform(0, 1, size=(t_len,)) > 0.3).astype(np.float32),
            "energy": rng.standard_normal((t_len,)).astype(np.float32),
        }
        if with_prosody:
            payload["stress"] = np.array([0, 4, 0, 2], dtype=np.int64)
            payload["tone"] = np.array([0, 1, 0, 0], dtype=np.int64)
            payload["latent"] = rng.standard_normal((t_len, 32)).astype(np.float32)

        feat_path = tmp_path / f"s{i}.npz"
        np.savez(feat_path, **payload)

        wav_path = tmp_path / f"s{i}.wav"
        wav = (0.1 * rng.standard_normal(t_len * dataset_v04.HOP_80HZ)).astype(np.float32)
        sf.write(wav_path, wav, dataset_v04.SAMPLE_RATE)

        rows.append(
            {
                "id": f"s{i}",
                "text": "test",
                "audio_path": str(wav_path),
                "feat_path": str(feat_path),
                "spk_id": spk_id,
            }
        )

    with manifest_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return manifest_path, rows


def test_spectral_losses_float16_finite_and_grad():
    torch.manual_seed(0)
    pred = torch.randn(2, 4096, dtype=torch.float16, requires_grad=True)
    target = torch.randn(2, 4096, dtype=torch.float16)

    mel_fn = MelSpectrogramLoss()
    stft_fn = MultiScaleSTFTLoss()

    mel_loss = mel_fn(pred, target)
    stft_loss = stft_fn(pred, target)

    assert mel_loss.ndim == 0 and torch.isfinite(mel_loss)
    assert stft_loss.ndim == 0 and torch.isfinite(stft_loss)

    (mel_loss + stft_loss).backward()
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()


def test_dataset_v04_pad_id_missing_prosody_and_streaming_stats(tmp_path: Path):
    assert dataset_v04.PAD_ID == 2

    manifest_path, _ = _make_tiny_dataset(tmp_path, n_samples=3, with_prosody=False)
    rows = dataset_v04.load_manifest(manifest_path)
    assert dataset_v04.infer_num_speakers(rows) == 2

    # Different phoneme length row to verify PAD_ID == 2 padding.
    with np.load(rows[0]["feat_path"]) as z:
        short = {k: z[k] for k in z.files}
    short["ids"] = short["ids"][:2]
    short["durs"] = np.array([6, 6], dtype=np.int64)
    short_path = tmp_path / "short.npz"
    np.savez(short_path, **short)
    rows_pad = [dict(rows[0], feat_path=str(short_path)), rows[1]]

    batch = dataset_v04.build_batch_v04(rows_pad, crop_frames=10, rng=np.random.default_rng(0))
    assert (batch["ids"][0, 2:] == 2).all()
    assert (batch["stress"] == 0).all()
    assert (batch["tone"] == 0).all()
    assert "latent" not in batch

    # Streaming stats must match exact numpy mean/std computed in float64.
    stats = dataset_v04.compute_feature_stats(rows, min_std=1e-3)
    mcep_all = np.concatenate([dataset_v04.load_sample_v04(r).mcep for r in rows], axis=0).astype(np.float64)
    lf0_all = np.concatenate(
        [
            s.log_f0[s.voicing > 0.5]
            for s in (dataset_v04.load_sample_v04(r) for r in rows)
            if (s.voicing > 0.5).any()
        ],
        axis=0,
    ).astype(np.float64)

    np.testing.assert_allclose(stats["mcep_mean"], mcep_all.mean(axis=0).astype(np.float32), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(
        stats["mcep_std"], np.maximum(mcep_all.std(axis=0), 1e-3).astype(np.float32), rtol=1e-4, atol=1e-4
    )
    np.testing.assert_allclose(stats["lf0_mean"], np.float32(lf0_all.mean()), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(stats["lf0_std"], np.float32(max(lf0_all.std(), 1e-3)), rtol=1e-4, atol=1e-4)


def test_train_v04_stage1_and_stage3_save_resume(tmp_path: Path):
    manifest_path, _ = _make_tiny_dataset(tmp_path, n_samples=3, with_prosody=True)
    tiny_cfg = tmp_path / "pred_cfg.json"
    tiny_cfg.write_text(
        json.dumps(
            {
                "enc_dim": 16,
                "enc_heads": 2,
                "enc_loops": 2,
                "enc_window": 16,
                "enc_lookahead": 2,
                "dec_dim": 24,
                "dec_heads": 2,
                "dec_loops": 2,
                "dec_window": 16,
                "dec_lookahead": 2,
                "dur_hidden": 16,
                "vocoder": {"dim": 16, "blocks": 4},
            }
        ),
        encoding="utf-8",
    )

    out_s1 = tmp_path / "run_s1"
    rc = train_v04.main(
        [
            "--manifest", str(manifest_path),
            "--out-dir", str(out_s1),
            "--model-config", str(tiny_cfg),
            "--stage", "1",
            "--steps", "2",
            "--batch-size", "2",
            "--crop-frames", "8",
            "--save-every", "1",
            "--val-every", "2",
            "--log-every", "1",
            "--val-fraction", "0.34",
            "--device", "cpu",
            "--threads", "1",
        ]
    )
    assert rc == 0
    s1_latest = out_s1 / "checkpoints" / "ckpt_latest.pt"
    s1_best = out_s1 / "checkpoints" / "ckpt_best.pt"
    assert s1_latest.is_file()
    assert s1_best.is_file()
    ck1 = torch.load(s1_latest, map_location="cpu", weights_only=False)
    assert ck1["step"] == 2
    assert ck1["model_config"]["num_speakers"] == 2
    assert ck1["model_config"]["pad_id"] == 2

    # Resume into stage 3 for 2 more steps (total 4), exercising TF duration mixing & voice dropout.
    out_s3 = tmp_path / "run_s3"
    rc = train_v04.main(
        [
            "--manifest", str(manifest_path),
            "--out-dir", str(out_s3),
            "--resume", str(s1_latest),
            "--stage", "3",
            "--steps", "4",
            "--batch-size", "2",
            "--crop-frames", "8",
            "--tf-ratio", "0.8",
            "--tf-end", "0.2",
            "--voice-dropout", "0.1",
            "--save-every", "2",
            "--val-every", "2",
            "--log-every", "1",
            "--val-fraction", "0.34",
            "--device", "cpu",
            "--threads", "1",
        ]
    )
    assert rc == 0
    s3_latest = out_s3 / "checkpoints" / "ckpt_latest.pt"
    assert s3_latest.is_file()
    assert (out_s3 / "checkpoints" / "ckpt_best.pt").is_file()
    ck3 = torch.load(s3_latest, map_location="cpu", weights_only=False)
    assert ck3["step"] == 4
    assert ck3["model_config"]["enc_dim"] == 16
    assert ck3["model_config"]["dec_dim"] == 24


def test_train_vocoder_v04_smoke_and_init_voice(tmp_path: Path):
    manifest_path, _ = _make_tiny_dataset(tmp_path, n_samples=3, with_prosody=True)
    pred_cfg = tmp_path / "pred_cfg.json"
    pred_cfg.write_text(
        json.dumps(
            {
                "enc_dim": 16,
                "enc_heads": 2,
                "enc_loops": 2,
                "dec_dim": 24,
                "dec_heads": 2,
                "dec_loops": 2,
                "dur_hidden": 16,
                "vocoder": {"dim": 16, "blocks": 4},
            }
        ),
        encoding="utf-8",
    )
    voc_cfg = tmp_path / "voc_cfg.json"
    voc_cfg.write_text(json.dumps({"dim": 16, "mid_dim": 32, "head_mid": 16}), encoding="utf-8")

    # Quick 1-step predictor run to seed --init-voice-from.
    pred_out = tmp_path / "pred_seed"
    assert train_v04.main(
        [
            "--manifest", str(manifest_path),
            "--out-dir", str(pred_out),
            "--model-config", str(pred_cfg),
            "--stage", "1",
            "--steps", "1",
            "--batch-size", "2",
            "--crop-frames", "8",
            "--save-every", "1",
            "--val-every", "1",
            "--device", "cpu",
            "--threads", "1",
        ]
    ) == 0
    pred_ckpt = pred_out / "checkpoints" / "ckpt_latest.pt"

    voc_out = tmp_path / "voc_run"
    rc = train_vocoder_v04.main(
        [
            "--manifest", str(manifest_path),
            "--out-dir", str(voc_out),
            "--vocoder-config", str(voc_cfg),
            "--init-voice-from", str(pred_ckpt),
            "--steps", "2",
            "--batch-size", "2",
            "--crop-frames", "8",
            "--save-every", "1",
            "--val-every", "2",
            "--log-every", "1",
            "--val-fraction", "0.34",
            "--device", "cpu",
            "--threads", "1",
        ]
    )
    assert rc == 0
    voc_latest = voc_out / "checkpoints" / "voc_latest.pt"
    voc_best = voc_out / "checkpoints" / "voc_best.pt"
    assert voc_latest.is_file()
    assert voc_best.is_file()
    ck = torch.load(voc_latest, map_location="cpu", weights_only=False)
    assert ck["step"] == 2
    assert ck["vocoder_config"]["dim"] == 16
    assert ck["voice_table"].shape[0] == 2

    # Resume vocoder training cleanly from voc_latest.pt with chunked validation (batch_size=1).
    rc = train_vocoder_v04.main(
        [
            "--manifest", str(manifest_path),
            "--out-dir", str(voc_out),
            "--resume", str(voc_latest),
            "--steps", "3",
            "--batch-size", "1",
            "--crop-frames", "8",
            "--save-every", "1",
            "--val-every", "1",
            "--log-every", "1",
            "--val-fraction", "0.7",
            "--device", "cpu",
            "--threads", "1",
        ]
    )
    assert rc == 0
    ck_resumed = torch.load(voc_latest, map_location="cpu", weights_only=False)
    assert ck_resumed["step"] == 3


def test_infer_num_speakers_from_npz_and_stage_freezing(tmp_path: Path):
    # spk_id omitted/None in manifest JSON and stored as 1-element 1D array inside .npz.
    npz_path = tmp_path / "only_npz.npz"
    np.savez(
        npz_path,
        ids=np.array([65, 66], dtype=np.int64),
        spk_id=np.array([3], dtype=np.int64),
        durs=np.array([2, 2], dtype=np.int64),
        mcep=np.zeros((4, 48), dtype=np.float32),
        bap=np.zeros((4, 5), dtype=np.float32),
        log_f0=np.full((4,), 5.0, dtype=np.float32),
        voicing=np.ones((4,), dtype=np.float32),
        energy=np.zeros((4,), dtype=np.float32),
    )
    rows = [{"id": "a", "feat_path": str(npz_path)}, {"id": "b", "feat_path": str(npz_path), "spk_id": None}]
    assert dataset_v04.infer_num_speakers(rows) == 4
    assert dataset_v04.load_sample_v04(rows[0]).spk_id == 3

    from chotu_tts.models.v04_ipa.predictor import ChotuV04Predictor

    model = ChotuV04Predictor(
        {"enc_dim": 16, "enc_heads": 2, "enc_loops": 2, "dec_dim": 24, "dec_heads": 2, "dec_loops": 2, "dur_hidden": 16}
    )
    s1 = train_v04._apply_stage_freezing(model, 1)
    assert s1 and all(n.startswith(("emb.", "stress_emb.", "tone_emb.", "voice_table", "encoder.", "dur_head.")) for n in s1)
    s2 = train_v04._apply_stage_freezing(model, 2)
    assert s2 and all(n.startswith(("dec_in.", "decoder.", "out_head.")) for n in s2)
    s3 = train_v04._apply_stage_freezing(model, 3)
    assert len(s3) == sum(1 for _ in model.parameters())
