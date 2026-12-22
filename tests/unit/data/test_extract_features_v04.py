from __future__ import annotations

import json
import subprocess
import sys
import types
import wave
from pathlib import Path

import numpy as np
import pytest

DATA_DIR = Path(__file__).resolve().parents[3] / "data"
if str(DATA_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_DIR))

import extract_features as ef  # noqa: E402


class TestRunningStats:
    def test_matches_concatenate_mean_and_std(self) -> None:
        rng = np.random.default_rng(42)
        arrays = [
            rng.normal(loc=-2.5, scale=1.2, size=17).astype(np.float32),
            rng.normal(loc=0.4, scale=3.1, size=203).astype(np.float32),
            rng.normal(loc=1000.0, scale=0.05, size=51).astype(np.float32),
            rng.normal(loc=-12.0, scale=0.8, size=1).astype(np.float32),
        ]
        stats = ef._RunningStats()
        for arr in arrays:
            stats.merge(*ef._array_stats(arr))
        mean, std = stats.finalize(min_std=1e-4)

        all_e = np.concatenate(arrays).astype(np.float64)
        assert mean == pytest.approx(float(all_e.mean()), rel=1e-10, abs=1e-10)
        assert std == pytest.approx(float(all_e.std()), rel=1e-10, abs=1e-10)

    def test_ignores_empty_arrays_and_clamps_min_std(self) -> None:
        stats = ef._RunningStats()
        stats.update(np.array([], dtype=np.float32))
        stats.update(np.full(10, 3.5, dtype=np.float32))
        mean, std = stats.finalize(min_std=1e-4)
        assert mean == pytest.approx(3.5, abs=1e-12)
        assert std == pytest.approx(1e-4, abs=1e-12)

    def test_finalize_empty_raises(self) -> None:
        with pytest.raises(ValueError, match="zero samples"):
            ef._RunningStats().finalize()


class TestReconcileDursFrames:
    def test_exact_sum_unchanged(self) -> None:
        out = ef._reconcile_durs_frames([0, 3, 5, 2], t80=10)
        assert out.dtype == np.int64
        np.testing.assert_array_equal(out, np.array([0, 3, 5, 2], dtype=np.int64))

    def test_positive_drift(self) -> None:
        out = ef._reconcile_durs_frames([2, 6, 4], t80=14)
        assert out.dtype == np.int64
        assert int(out.sum()) == 14
        assert np.all(out >= 0)
        # Longest segments get the drift frames first.
        np.testing.assert_array_equal(out, np.array([2, 7, 5], dtype=np.int64))

    def test_negative_drift_prefers_positive(self) -> None:
        out = ef._reconcile_durs_frames([1, 5, 3, 1], t80=8)
        assert out.dtype == np.int64
        assert int(out.sum()) == 8
        assert np.all(out >= 1)
        np.testing.assert_array_equal(out, np.array([1, 4, 2, 1], dtype=np.int64))

    def test_negative_drift_allows_zero_when_more_phones_than_frames(self) -> None:
        out = ef._reconcile_durs_frames([1, 1, 1, 1, 1], t80=3)
        assert out.dtype == np.int64
        assert int(out.sum()) == 3
        assert np.all(out >= 0)

    def test_rejects_negative_and_empty_mismatch(self) -> None:
        with pytest.raises(ValueError, match="negative"):
            ef._reconcile_durs_frames([2, -1, 3], t80=4)
        with pytest.raises(ValueError, match="Empty durs_frames"):
            ef._reconcile_durs_frames([], t80=5)


def _fake_extract_80hz(wav: np.ndarray, t80: int) -> dict[str, np.ndarray]:
    return {
        "mcep": np.zeros((t80, 48), dtype=np.float32),
        "bap": np.zeros((t80, 5), dtype=np.float32),
        "log_f0": np.zeros((t80,), dtype=np.float32),
        "voicing": np.zeros((t80,), dtype=np.float32),
    }


def _block_textnorm(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = types.ModuleType("chotu_tts.cli.textnorm")

    def _boom(*args, **kwargs):
        raise AssertionError("text_to_phoneme_ids must not be called for v0.4 rows")

    mod.text_to_phoneme_ids = _boom
    monkeypatch.setitem(sys.modules, "chotu_tts.cli.textnorm", mod)


class TestExtractOneAndMain:
    def test_v04_row_uses_precomputed_fields_without_textnorm(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _block_textnorm(monkeypatch)
        feats_dir = tmp_path / "feats"
        feats_dir.mkdir()
        ef._worker_init("", str(feats_dir), False)

        t80 = 10
        fake_wav = np.zeros(t80 * ef.HOP_80HZ, dtype=np.float32)
        raw_energy = np.linspace(-3.0, 1.0, t80, dtype=np.float32)
        monkeypatch.setattr(ef, "_read_wav", lambda p: fake_wav)
        monkeypatch.setattr(ef, "n_frames_80hz", lambda n: t80)
        monkeypatch.setattr(ef, "compute_log_energy_80hz", lambda w, t: raw_energy)
        monkeypatch.setattr(ef, "extract_80hz_features", _fake_extract_80hz)

        row = {
            "id": "u001",
            "wav": str(tmp_path / "u001.wav"),
            "lang": "hi-in",
            "ids": [4, 7, 9],
            "durs_frames": [3, 4, 2],  # sum=9, drift of +1 from t80=10
            "stress": [0, 1, 0],
            "tone": [0, 0, 2],
        }
        idx, rec, stats = ef._extract_one((0, row, False, 0.0, 1.0))
        assert idx == 0
        assert stats is None
        assert rec["lang"] == "hi-in"
        assert rec["n_frames"] == t80

        with np.load(feats_dir / "u001.npz") as d:
            assert d["ids"].dtype == np.int64
            np.testing.assert_array_equal(d["ids"], np.array([4, 7, 9], dtype=np.int64))
            assert d["durs"].dtype == np.int64
            assert int(d["durs"].sum()) == t80
            np.testing.assert_array_equal(d["stress"], np.array([0, 1, 0], dtype=np.int64))
            np.testing.assert_array_equal(d["tone"], np.array([0, 0, 2], dtype=np.int64))

    def test_v04_row_defaults_missing_stress_and_tone_to_zeros(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _block_textnorm(monkeypatch)
        feats_dir = tmp_path / "feats"
        feats_dir.mkdir()
        ef._worker_init("", str(feats_dir), False)

        t80 = 8
        fake_wav = np.zeros(t80 * ef.HOP_80HZ, dtype=np.float32)
        monkeypatch.setattr(ef, "_read_wav", lambda p: fake_wav)
        monkeypatch.setattr(ef, "n_frames_80hz", lambda n: t80)
        monkeypatch.setattr(ef, "compute_log_energy_80hz", lambda w, t: np.ones(t, dtype=np.float32))
        monkeypatch.setattr(ef, "extract_80hz_features", _fake_extract_80hz)

        row = {
            "id": "u002",
            "wav": str(tmp_path / "u002.wav"),
            "ids": [1, 2, 3],
            "durs_frames": [2, 3, 3],
        }
        ef._extract_one((0, row, False, 0.0, 1.0))

        with np.load(feats_dir / "u002.npz") as d:
            assert d["stress"].dtype == np.int64
            assert d["tone"].dtype == np.int64
            np.testing.assert_array_equal(d["stress"], np.zeros(3, dtype=np.int64))
            np.testing.assert_array_equal(d["tone"], np.zeros(3, dtype=np.int64))

    def test_v04_row_honors_explicit_spk_id(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _block_textnorm(monkeypatch)
        feats_dir = tmp_path / "feats"
        feats_dir.mkdir()
        ef._worker_init("", str(feats_dir), False)

        t80 = 6
        monkeypatch.setattr(ef, "_read_wav", lambda p: np.zeros(t80 * ef.HOP_80HZ, dtype=np.float32))
        monkeypatch.setattr(ef, "n_frames_80hz", lambda n: t80)
        monkeypatch.setattr(ef, "compute_log_energy_80hz", lambda w, t: np.zeros(t, dtype=np.float32))
        monkeypatch.setattr(ef, "extract_80hz_features", _fake_extract_80hz)

        for cid, voice, spk_id in [("u_spk42", "af_heart", 42), ("u_spk0", "af_bella", 0)]:
            row = {
                "id": cid,
                "wav": str(tmp_path / f"{cid}.wav"),
                "voice": voice,
                "spk_id": spk_id,
                "ids": [1, 2],
                "durs_frames": [3, 3],
            }
            _, rec, _ = ef._extract_one((0, row, False, 0.0, 1.0))
            assert rec["spk_id"] == spk_id
            with np.load(feats_dir / f"{cid}.npz") as d:
                assert int(d["spk_id"]) == spk_id

        # None / absent spk_id falls back to VOICES.index(voice).
        for cid, extra in [("u_none", {"spk_id": None}), ("u_absent", {})]:
            row = {
                "id": cid,
                "wav": str(tmp_path / f"{cid}.wav"),
                "voice": "af_bella",
                "ids": [1, 2],
                "durs_frames": [3, 3],
                **extra,
            }
            _, rec, _ = ef._extract_one((0, row, False, 0.0, 1.0))
            expected = ef.VOICES.index("af_bella")
            assert rec["spk_id"] == expected
            with np.load(feats_dir / f"{cid}.npz") as d:
                assert int(d["spk_id"]) == expected

    def test_v03_row_still_calls_textnorm(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        called = {"n": 0}
        mod = types.ModuleType("chotu_tts.cli.textnorm")

        def _fake_g2p(text, vocab, voice):
            called["n"] += 1
            return [5, 6]

        mod.text_to_phoneme_ids = _fake_g2p
        monkeypatch.setitem(sys.modules, "chotu_tts.cli.textnorm", mod)

        feats_dir = tmp_path / "feats"
        feats_dir.mkdir()
        ef._worker_init(str(tmp_path / "vocab.json"), str(feats_dir), False)

        t80 = 6
        monkeypatch.setattr(ef, "_read_wav", lambda p: np.zeros(t80 * ef.HOP_80HZ, dtype=np.float32))
        monkeypatch.setattr(ef, "n_frames_80hz", lambda n: t80)
        monkeypatch.setattr(ef, "compute_log_energy_80hz", lambda w, t: np.zeros(t, dtype=np.float32))
        monkeypatch.setattr(ef, "extract_80hz_features", _fake_extract_80hz)

        row = {"id": "v3_001", "audio_path": str(tmp_path / "a.wav"), "text": "hi", "voice": "af_bella"}
        ef._extract_one((0, row, False, 0.0, 1.0))

        assert called["n"] == 1
        with np.load(feats_dir / "v3_001.npz") as d:
            assert "stress" not in d.files
            assert "tone" not in d.files
            np.testing.assert_array_equal(d["ids"], np.array([5, 6], dtype=np.int64))
            assert int(d["durs"].sum()) == t80

    def test_main_v04_streaming_energy_stats_and_lang(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _block_textnorm(monkeypatch)
        e1 = np.array([-4.0, -2.0, 0.0, 2.0, 4.0], dtype=np.float32)
        e2 = np.array([1.0, 3.0, 5.0], dtype=np.float32)
        energies = {"clip1.wav": e1, "clip2.wav": e2}

        manifest = tmp_path / "alignment.jsonl"
        manifest.write_text(
            "\n".join(
                json.dumps(r)
                for r in [
                    {
                        "id": "c1",
                        "wav": "clip1.wav",
                        "lang": "en-us",
                        "ids": [1, 2],
                        "durs_frames": [2, 3],
                    },
                    {
                        "id": "c2",
                        "wav": "clip2.wav",
                        "lang": "ta-in",
                        "ids": [3, 4],
                        "durs_frames": [1, 2],
                        "stress": [1, 0],
                        "tone": [0, 1],
                    },
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        monkeypatch.setattr(ef, "_read_wav", lambda p: np.full(len(energies[Path(p).name]), 1.0, dtype=np.float32))
        monkeypatch.setattr(ef, "n_frames_80hz", lambda n: n)
        monkeypatch.setattr(
            ef,
            "compute_log_energy_80hz",
            lambda wav, t80: e1 if t80 == len(e1) else e2,
        )
        monkeypatch.setattr(ef, "extract_80hz_features", _fake_extract_80hz)

        out_dir = tmp_path / "out"
        rc = ef.main(["--manifest", str(manifest), "--out-dir", str(out_dir), "--workers", "1"])
        assert rc == 0

        meta = json.loads((out_dir / "features_meta.json").read_text(encoding="utf-8"))
        all_e = np.concatenate([e1, e2]).astype(np.float64)
        assert meta["energy_norm"]["mean"] == pytest.approx(float(all_e.mean()), rel=1e-6, abs=1e-6)
        assert meta["energy_norm"]["std"] == pytest.approx(float(all_e.std()), rel=1e-6, abs=1e-6)

        out_rows = [
            json.loads(line)
            for line in (out_dir / "manifest_with_feats.jsonl").read_text(encoding="utf-8").splitlines()
            if line
        ]
        assert [r["lang"] for r in out_rows] == ["en-us", "ta-in"]
        with np.load(out_dir / "feats" / "c2.npz") as d:
            np.testing.assert_array_equal(d["stress"], np.array([1, 0], dtype=np.int64))
            np.testing.assert_array_equal(d["tone"], np.array([0, 1], dtype=np.int64))
            assert not (out_dir / "feats" / "c2.raw.npz").exists()

    def test_main_v04_handles_null_wav_when_audio_path_present(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _block_textnorm(monkeypatch)
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text(
            json.dumps(
                {
                    "id": "c_null_wav",
                    "audio_path": "clip.wav",
                    "wav": None,
                    "lang": "en-us",
                    "ids": [1, 2],
                    "durs_frames": [2, 2],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        t80 = 4
        monkeypatch.setattr(ef, "_read_wav", lambda p: np.zeros(t80 * ef.HOP_80HZ, dtype=np.float32))
        monkeypatch.setattr(ef, "n_frames_80hz", lambda n: t80)
        monkeypatch.setattr(ef, "compute_log_energy_80hz", lambda w, t: np.linspace(-1, 1, t, dtype=np.float32))
        monkeypatch.setattr(ef, "extract_80hz_features", _fake_extract_80hz)

        out_dir = tmp_path / "out"
        rc = ef.main(["--manifest", str(manifest), "--out-dir", str(out_dir), "--workers", "1"])
        assert rc == 0
        assert (out_dir / "feats" / "c_null_wav.npz").exists()

    def test_main_v04_does_not_import_hub_for_pure_v04(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _block_textnorm(monkeypatch)
        bad_hub = types.ModuleType("chotu_tts.cli.hub")

        def _boom():
            raise AssertionError("get_vocab_path must not be called for pure v0.4 manifest")

        bad_hub.get_vocab_path = _boom
        monkeypatch.setitem(sys.modules, "chotu_tts.cli.hub", bad_hub)

        manifest = tmp_path / "alignment.jsonl"
        manifest.write_text(
            json.dumps({"id": "h1", "wav": "h1.wav", "ids": [1, 2], "durs_frames": [2, 2]}) + "\n",
            encoding="utf-8",
        )
        t80 = 4
        monkeypatch.setattr(ef, "_read_wav", lambda p: np.zeros(t80 * ef.HOP_80HZ, dtype=np.float32))
        monkeypatch.setattr(ef, "n_frames_80hz", lambda n: t80)
        monkeypatch.setattr(ef, "compute_log_energy_80hz", lambda w, t: np.zeros(t, dtype=np.float32))
        monkeypatch.setattr(ef, "extract_80hz_features", _fake_extract_80hz)

        out_dir = tmp_path / "out"
        rc = ef.main(["--manifest", str(manifest), "--out-dir", str(out_dir), "--workers", "1"])
        assert rc == 0

    def test_main_resume_from_raw_npz_preserves_stress_tone_and_merges_stats(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _block_textnorm(monkeypatch)
        out_dir = tmp_path / "out"
        feats_dir = out_dir / "feats"
        feats_dir.mkdir(parents=True)

        e1 = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.float32)
        e2 = np.array([2.0, 4.0], dtype=np.float32)
        for cid, e, ids, durs, stress, tone in [
            ("r1", e1, [1, 2], [2, 2], [0, 1], [2, 0]),
            ("r2", e2, [3, 4], [1, 1], [1, 0], [0, 1]),
        ]:
            t = len(e)
            np.savez(
                feats_dir / f"{cid}.raw.npz",
                ids=np.asarray(ids, dtype=np.int64),
                spk_id=np.int64(0),
                durs=np.asarray(durs, dtype=np.int64),
                mcep=np.zeros((t, 48), dtype=np.float32),
                bap=np.zeros((t, 5), dtype=np.float32),
                log_f0=np.zeros((t,), dtype=np.float32),
                voicing=np.zeros((t,), dtype=np.float32),
                energy=e,
                stress=np.asarray(stress, dtype=np.int64),
                tone=np.asarray(tone, dtype=np.int64),
            )

        manifest = tmp_path / "alignment.jsonl"
        manifest.write_text(
            "\n".join(
                json.dumps(r)
                for r in [
                    {"id": "r1", "wav": "r1.wav", "lang": "hi-in", "ids": [1, 2], "durs_frames": [2, 2]},
                    {"id": "r2", "wav": "r2.wav", "lang": "ta-in", "ids": [3, 4], "durs_frames": [1, 1]},
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        # Resume must read from .raw.npz without calling _read_wav or feature extraction.
        monkeypatch.setattr(ef, "_read_wav", lambda p: (_ for _ in ()).throw(AssertionError("should resume")))

        rc = ef.main(["--manifest", str(manifest), "--out-dir", str(out_dir), "--workers", "1", "--resume"])
        assert rc == 0

        all_e = np.concatenate([e1, e2]).astype(np.float64)
        expected_mean = float(all_e.mean())
        expected_std = float(all_e.std())
        meta = json.loads((out_dir / "features_meta.json").read_text(encoding="utf-8"))
        assert meta["energy_norm"]["mean"] == pytest.approx(expected_mean, rel=1e-6, abs=1e-6)
        assert meta["energy_norm"]["std"] == pytest.approx(expected_std, rel=1e-6, abs=1e-6)

        with np.load(feats_dir / "r1.npz") as d:
            np.testing.assert_array_equal(d["stress"], np.array([0, 1], dtype=np.int64))
            np.testing.assert_array_equal(d["tone"], np.array([2, 0], dtype=np.int64))
            np.testing.assert_allclose(d["energy"], (e1 - expected_mean) / expected_std, rtol=1e-5, atol=1e-5)
            assert not (feats_dir / "r1.raw.npz").exists()

    def test_main_v04_real_audio_multiprocessing(self, tmp_path: Path) -> None:
        from features import compute_log_energy_80hz, n_frames_80hz

        def write_tone(path: Path, seconds: float, freq: float) -> np.ndarray:
            t = np.arange(int(seconds * ef.FS)) / ef.FS
            samples = (0.25 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
            pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
            with wave.open(str(path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(ef.FS)
                wf.writeframes(pcm.tobytes())
            return samples

        w1 = tmp_path / "m1.wav"
        w2 = tmp_path / "m2.wav"
        s1 = write_tone(w1, 0.3, 140.0)
        s2 = write_tone(w2, 0.4, 210.0)
        t1 = n_frames_80hz(len(s1))
        t2 = n_frames_80hz(len(s2))

        manifest = tmp_path / "alignment.jsonl"
        manifest.write_text(
            "\n".join(
                json.dumps(r)
                for r in [
                    {
                        "id": "m1",
                        "wav": "m1.wav",
                        "lang": "hi-in",
                        "ids": [2, 5, 8],
                        "durs_frames": [t1 // 3, t1 // 3, t1 - 2 * (t1 // 3)],
                        "stress": [0, 1, 0],
                        "tone": [0, 2, 0],
                    },
                    {
                        "id": "m2",
                        "wav": "m2.wav",
                        "lang": "en-us",
                        "ids": [3, 6],
                        "durs_frames": [t2 // 2, t2 - (t2 // 2) - 1],  # deliberate -1 rounding drift
                    },
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        out_dir = tmp_path / "out_mp"
        r = subprocess.run(
            [
                sys.executable,
                str(DATA_DIR / "extract_features.py"),
                "--manifest",
                str(manifest),
                "--out-dir",
                str(out_dir),
                "--workers",
                "2",
            ],
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0, r.stderr

        out_rows = [
            json.loads(line)
            for line in (out_dir / "manifest_with_feats.jsonl").read_text(encoding="utf-8").splitlines()
            if line
        ]
        assert [row["id"] for row in out_rows] == ["m1", "m2"]
        assert [row["lang"] for row in out_rows] == ["hi-in", "en-us"]

        with np.load(out_dir / "feats" / "m1.npz") as d1:
            assert int(d1["durs"].sum()) == t1
            np.testing.assert_array_equal(d1["stress"], np.array([0, 1, 0], dtype=np.int64))
            np.testing.assert_array_equal(d1["tone"], np.array([0, 2, 0], dtype=np.int64))
            assert not (out_dir / "feats" / "m1.raw.npz").exists()

        with np.load(out_dir / "feats" / "m2.npz") as d2:
            assert int(d2["durs"].sum()) == t2
            np.testing.assert_array_equal(d2["stress"], np.zeros(2, dtype=np.int64))
            np.testing.assert_array_equal(d2["tone"], np.zeros(2, dtype=np.int64))
            assert not (out_dir / "feats" / "m2.raw.npz").exists()

        # Verify energy_norm matches raw log energy from the actual quantized WAVs.
        e1 = compute_log_energy_80hz(ef._read_wav(w1), t1).astype(np.float32)
        e2 = compute_log_energy_80hz(ef._read_wav(w2), t2).astype(np.float32)
        all_e = np.concatenate([e1, e2]).astype(np.float64)
        meta = json.loads((out_dir / "features_meta.json").read_text(encoding="utf-8"))
        assert meta["energy_norm"]["mean"] == pytest.approx(float(all_e.mean()), rel=1e-6, abs=1e-6)
        assert meta["energy_norm"]["std"] == pytest.approx(float(all_e.std()), rel=1e-6, abs=1e-6)
