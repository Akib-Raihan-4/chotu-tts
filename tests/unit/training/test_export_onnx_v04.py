from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from chotu_tts.inference.onnx_v04 import ChotuV04OnnxSession, text_ipa_to_v04_inputs
from chotu_tts.models.v04_ipa.predictor import ChotuV04Predictor
from chotu_tts.models.v04_ipa.vocoder import ChotuV04Vocoder
from chotu_tts.models.v04_ipa.voice_layout import VoiceLayout
from training.export_onnx_v04 import export_v04, export_voices, main as export_main


def _has_onnx_and_ort() -> bool:
    try:
        import onnx  # noqa: F401
        import onnxruntime  # noqa: F401
        return True
    except ImportError:
        return False


def _tiny_models() -> tuple[ChotuV04Predictor, ChotuV04Vocoder]:
    torch.manual_seed(42)
    voc_cfg = {
        "dim": 16,
        "mid_dim": 32,
        "head_mid": 16,
        "latent_dim": 8,
        "n_mcep": 12,
        "n_bap": 5,
        "lookahead": 1,
        "blocks": 4,
    }
    pred_cfg = {
        "vocab_size": 64,
        "pad_id": 2,
        "num_speakers": 3,
        "enc_dim": 16,
        "enc_heads": 4,
        "enc_loops": 2,
        "enc_sinks": 1,
        "enc_window": 8,
        "enc_lookahead": 2,
        "dec_dim": 24,
        "dec_heads": 4,
        "dec_loops": 2,
        "dec_sinks": 1,
        "dec_window": 12,
        "dec_lookahead": 2,
        "dur_hidden": 16,
        "n_mcep": 12,
        "n_bap": 5,
        "n_latent": 8,
        "n_stress": 8,
        "n_tone": 6,
        "vocoder": voc_cfg,
    }
    pred = ChotuV04Predictor(pred_cfg).eval()
    voc = ChotuV04Vocoder(voc_cfg).eval()
    return pred, voc


def test_export_voices_sizes_and_roundtrip(tmp_path: Path) -> None:
    layout = VoiceLayout.from_config()
    assert layout.total == 5312

    rng = np.random.default_rng(0)
    voice_table = rng.standard_normal((2, layout.total), dtype=np.float32)

    info = export_voices(voice_table, layout, tmp_path, fp16=True)
    assert info["num_speakers"] == 2
    assert info["voice_floats"] == layout.total
    assert info["nbytes_fp32"] == layout.total * 4
    assert info["nbytes_fp16"] == layout.total * 2

    p32 = tmp_path / "voices" / "spk_000.bin"
    p16 = tmp_path / "voices" / "spk_000.fp16.bin"
    assert p32.stat().st_size == 21248
    assert p16.stat().st_size == 10624

    # Validate load_voice auto-detection without needing ONNX sessions.
    sess = object.__new__(ChotuV04OnnxSession)
    sess.out_dir = tmp_path
    sess.meta = {"files": {"voices_dir": "voices"}}
    sess.voice_floats = layout.total

    loaded32 = sess.load_voice(0)
    assert loaded32.dtype == np.float32
    np.testing.assert_array_equal(loaded32, voice_table[0])

    loaded16 = sess.load_voice(p16)
    assert loaded16.dtype == np.float32
    np.testing.assert_allclose(loaded16, voice_table[0], atol=1e-2, rtol=1e-3)

    npy_path = tmp_path / "voices" / "spk_001.npy"
    np.save(npy_path, voice_table[1])
    np.testing.assert_array_equal(sess.load_voice(npy_path), voice_table[1])

    bad_path = tmp_path / "voices" / "bad.bin"
    bad_path.write_bytes(b"\x00" * 123)
    with pytest.raises(ValueError, match="expected"):
        sess.load_voice(bad_path)


def test_text_ipa_to_v04_inputs_stress_and_tone() -> None:
    vocab_path = Path("data/vocab_v04.json")
    if not vocab_path.is_file():
        pytest.skip("data/vocab_v04.json not present")

    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    ipa = "ˈna˥maˌste"
    ids, stress, tone = text_ipa_to_v04_inputs(ipa, vocab_path=vocab_path)

    assert ids.dtype == np.int64
    assert stress.dtype == np.int64
    assert tone.dtype == np.int64
    assert ids.shape == stress.shape == tone.shape == (len("namaste"),)
    assert ids[0] == vocab["n"]
    assert ids[1] == vocab["a"]
    assert stress[0] == 4  # primary stress attaches to next base phoneme ('n')
    assert tone[1] == 1  # high tone attaches to preceding base phoneme ('a')
    assert stress[4] == 2  # secondary stress attaches to 's'

    ids_be, stress_be, tone_be = text_ipa_to_v04_inputs(
        ipa, vocab_path=vocab_path, add_bos_eos=True
    )
    assert ids_be.shape == (len("namaste") + 2,)
    assert ids_be[0] == vocab["BOS"]
    assert ids_be[-1] == vocab["EOS"]
    assert stress_be[0] == 0 and tone_be[-1] == 0


@pytest.mark.skipif(not _has_onnx_and_ort(), reason="onnx and/or onnxruntime not installed")
def test_export_and_parity_tiny_models(tmp_path: Path) -> None:
    pred, voc = _tiny_models()
    out_dir = tmp_path / "export"

    meta = export_v04(
        pred,
        out_dir,
        vocoder=voc,
        opset=17,
        fp16_voices=True,
        verify=True,
    )
    assert (out_dir / "encoder_v04.onnx").is_file()
    assert (out_dir / "decoder_v04.onnx").is_file()
    assert (out_dir / "vocoder_v04.onnx").is_file()
    assert (out_dir / "meta_v04.json").is_file()
    assert meta["pad_id"] == 2
    assert meta["frame_rate_hz"] == 80
    assert meta["sample_rate"] == 24000
    assert meta["num_speakers"] == 3
    assert meta["voice_floats"] == pred.layout.total

    sess = ChotuV04OnnxSession(out_dir)
    assert sess.voc_sess is not None

    # Test dynamic shapes (different B and sequence lengths from export dummy shapes: P=12, T=20).
    bsz, p_len = 2, 7
    ids = torch.randint(0, pred.vocab_size, (bsz, p_len), dtype=torch.int64)
    stress = torch.randint(0, pred.n_stress, (bsz, p_len), dtype=torch.int64)
    tone = torch.randint(0, pred.n_tone, (bsz, p_len), dtype=torch.int64)
    p_mask = torch.ones((bsz, p_len), dtype=torch.float32)
    p_mask[1, -2:] = 0.0
    voice_vec = pred.voice_table[:bsz].detach().clone()

    with torch.no_grad():
        parts = pred.split_voice(voice_vec)
        enc_pt, log_dur_pt = pred.encode_phonemes_voice(
            ids,
            parts["enc_spk"],
            p_mask=p_mask,
            enc_sink_k=parts["sink_k"],
            enc_sink_v=parts["sink_v"],
            enc_film=parts["enc_film"],
            stress=stress,
            tone=tone,
        )
    enc_ort, log_dur_ort = sess.enc_sess.run(
        None,
        {
            "ids": ids.numpy(),
            "stress": stress.numpy(),
            "tone": tone.numpy(),
            "p_mask": p_mask.numpy(),
            "voice_vec": voice_vec.numpy(),
        },
    )
    np.testing.assert_allclose(enc_ort, enc_pt.numpy(), atol=1e-4)
    np.testing.assert_allclose(log_dur_ort, log_dur_pt.numpy(), atol=1e-4)

    # Decoder parity with dynamic T=15 (different from export T=20).
    t_len = 15
    exp_enc = torch.randn((bsz, t_len, pred.enc_dim), dtype=torch.float32)
    pos = torch.randn((bsz, t_len, 6), dtype=torch.float32)
    f_mask = torch.ones((bsz, t_len), dtype=torch.float32)
    f_mask[1, -3:] = 0.0

    with torch.no_grad():
        dec_sk, dec_sv = pred._dec_sinks(parts)
        dec_pt = pred.decode_frames_voice(
            exp_enc,
            pos,
            parts["dec_proj"],
            parts["dec_film"].view(bsz, pred.dec_loops, 2, pred.dec_dim),
            dec_sk,
            dec_sv,
            f_mask=f_mask,
        )
    dec_ort = sess.dec_sess.run(
        None,
        {
            "exp_enc": exp_enc.numpy(),
            "pos": pos.numpy(),
            "f_mask": f_mask.numpy(),
            "voice_vec": voice_vec.numpy(),
        },
    )
    for a, b in zip(dec_ort, dec_pt):
        np.testing.assert_allclose(a, b.numpy(), atol=1e-4)

    # Vocoder parity with dynamic T=11.
    t_voc = 11
    lf0 = torch.full((bsz, t_voc), 5.0, dtype=torch.float32)
    voi = torch.full((bsz, t_voc), 0.7, dtype=torch.float32)
    mcep = torch.randn((bsz, t_voc, voc.n_mcep), dtype=torch.float32) * 0.5
    bap = torch.full((bsz, t_voc, voc.n_bap), 0.2, dtype=torch.float32)
    lat = torch.randn((bsz, t_voc, voc.latent_dim), dtype=torch.float32) * 0.3
    energy = torch.randn((bsz, t_voc), dtype=torch.float32) * 0.2
    voc_film = parts["voc_film"].view(bsz, len(voc.blocks), 2, voc.dim)

    with torch.no_grad():
        wav_pt = voc(lf0, voi, mcep, bap, lat, energy, voc_film)
    feats = torch.cat(
        [lf0.unsqueeze(-1), voi.unsqueeze(-1), mcep, bap, lat, energy.unsqueeze(-1)],
        dim=-1,
    )
    wav_ort = sess.voc_sess.run(
        None, {"feats": feats.numpy(), "voice_vec": voice_vec.numpy()}
    )[0]
    assert wav_ort.shape == (bsz, t_voc * 300)
    np.testing.assert_allclose(wav_ort, wav_pt.numpy(), atol=5e-3)
    assert float(np.mean(np.abs(wav_ort - wav_pt.numpy()))) < 1e-4

    # High-level synthesize_features and synthesize API.
    ids_1 = np.array([3, 4, 5, 6, 7], dtype=np.int64)
    feat_out = sess.synthesize_features(ids_1, voice=1, speed=1.2)
    assert set(feat_out.keys()) == {
        "log_dur",
        "durs",
        "lf0",
        "voi",
        "mcep",
        "bap",
        "latent",
        "energy",
    }
    total_frames = int(feat_out["durs"].sum())
    assert feat_out["mcep"].shape == (1, total_frames, voc.n_mcep)

    wav, sr = sess.synthesize(ids_1, voice=out_dir / "voices" / "spk_001.fp16.bin", speed=1.2)
    assert sr == 24000
    assert wav.ndim == 1
    assert np.isfinite(wav).all()

    # Input validation edge cases.
    with pytest.raises(ValueError, match="non-empty"):
        sess.synthesize_features([], voice=0)
    for bad_speed in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="speed"):
            sess.synthesize_features(ids_1, voice=0, speed=bad_speed)
    with pytest.raises(ValueError, match="stress length"):
        sess.synthesize_features(ids_1, stress=[0, 1], voice=0)
    with pytest.raises(ValueError, match="tone length"):
        sess.synthesize_features(ids_1, tone=[0, 1], voice=0)

    # Long-sequence decoder parity (T=270 > 256 exercises chunked attention in PyTorch).
    t_long = 270
    exp_enc_l = torch.randn((1, t_long, pred.enc_dim), dtype=torch.float32)
    pos_l = torch.randn((1, t_long, 6), dtype=torch.float32)
    f_mask_l = torch.ones((1, t_long), dtype=torch.float32)
    vvec_l = pred.voice_table[:1].detach().clone()
    with torch.no_grad():
        parts_l = pred.split_voice(vvec_l)
        dsk_l, dsv_l = pred._dec_sinks(parts_l)
        dec_pt_l = pred.decode_frames_voice(
            exp_enc_l,
            pos_l,
            parts_l["dec_proj"],
            parts_l["dec_film"].view(1, pred.dec_loops, 2, pred.dec_dim),
            dsk_l,
            dsv_l,
            f_mask=f_mask_l,
        )
    dec_ort_l = sess.dec_sess.run(
        None,
        {
            "exp_enc": exp_enc_l.numpy(),
            "pos": pos_l.numpy(),
            "f_mask": f_mask_l.numpy(),
            "voice_vec": vvec_l.numpy(),
        },
    )
    for a, b in zip(dec_ort_l, dec_pt_l):
        np.testing.assert_allclose(a, b.numpy(), atol=1e-4)


@pytest.mark.skipif(not _has_onnx_and_ort(), reason="onnx and/or onnxruntime not installed")
def test_export_cli_smoke(tmp_path: Path) -> None:
    pred, voc = _tiny_models()
    pred_ckpt = tmp_path / "pred.pt"
    voc_ckpt = tmp_path / "voc.pt"
    out_dir = tmp_path / "cli_export"

    # Simulate train_vocoder_v04.py saving an updated voice_table with trained voc_film.
    voc_vt = pred.voice_table.detach().clone() + 10.0
    sl = pred.layout.slices()["voc_film"]

    torch.save({"model_config": pred.config(), "model_state_dict": pred.state_dict()}, pred_ckpt)
    torch.save(
        {
            "vocoder_config": voc.config(),
            "vocoder_state_dict": voc.state_dict(),
            "voice_table": voc_vt,
        },
        voc_ckpt,
    )

    rc = export_main(
        [
            "--predictor-ckpt",
            str(pred_ckpt),
            "--vocoder-ckpt",
            str(voc_ckpt),
            "--out-dir",
            str(out_dir),
            "--fp16-voices",
            "--verify",
        ]
    )
    assert rc == 0
    assert (out_dir / "encoder_v04.onnx").is_file()
    assert (out_dir / "decoder_v04.onnx").is_file()
    assert (out_dir / "vocoder_v04.onnx").is_file()
    assert (out_dir / "voices" / "spk_000.fp16.bin").is_file()

    meta = json.loads((out_dir / "meta_v04.json").read_text(encoding="utf-8"))
    assert meta["merged_voc_film_from_vocoder_ckpt"] is True

    sess = ChotuV04OnnxSession(out_dir)
    spk0 = sess.load_voice(0)
    pred_spk0 = pred.voice_table[0].detach().numpy()
    voc_spk0 = voc_vt[0].detach().numpy()
    # voc_film slice comes from vocoder checkpoint; other slices stay from predictor.
    np.testing.assert_array_equal(spk0[sl], voc_spk0[sl])
    enc_sl = pred.layout.slices()["enc_spk"]
    np.testing.assert_array_equal(spk0[enc_sl], pred_spk0[enc_sl])


@pytest.mark.skipif(not _has_onnx_and_ort(), reason="onnx and/or onnxruntime not installed")
def test_export_predictor_only_and_mismatch_error(tmp_path: Path) -> None:
    pred, _ = _tiny_models()
    out_dir = tmp_path / "pred_only"
    meta = export_v04(pred, out_dir, vocoder=None, verify=True)
    assert meta["has_vocoder"] is False
    assert meta["files"]["vocoder"] is None
    assert not (out_dir / "vocoder_v04.onnx").exists()

    sess = ChotuV04OnnxSession(out_dir)
    assert sess.voc_sess is None
    feats = sess.synthesize_features([3, 4, 5], voice=0)
    assert feats["mcep"].shape[-1] == pred.n_mcep
    with pytest.raises(RuntimeError, match="vocoder_v04.onnx"):
        sess.synthesize([3, 4, 5], voice=0)

    # Incompatible vocoder must fail loudly before exporting.
    bad_voc = ChotuV04Vocoder({"dim": 32, "mid_dim": 64, "head_mid": 16, "latent_dim": 8, "n_mcep": 12, "n_bap": 5})
    with pytest.raises(ValueError, match="FiLM size mismatch"):
        export_v04(pred, tmp_path / "mismatch", vocoder=bad_voc)
