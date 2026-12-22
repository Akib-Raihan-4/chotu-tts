from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf
import torch

from training.aligner import ConformerCTCModel, LogMel, ctc_forced_align, load_wav, min_ctc_length


def test_forced_align_simple():
    t, v = 5, 3
    scores = torch.full((t, v), -10.0)
    scores[0, 0] = 10.0  # blank
    scores[1, 1] = 10.0  # target 1
    scores[2, 0] = 10.0  # blank
    scores[3, 2] = 10.0  # target 2
    scores[4, 0] = 10.0  # blank
    log_probs = scores.log_softmax(-1)

    durs, path = ctc_forced_align(log_probs, torch.tensor([1, 2]))
    assert durs.tolist() == [1, 1]
    assert path.tolist() == [-1, 0, -1, 1, -1]


def test_forced_align_repeated_target_needs_blank():
    t, v = 4, 2
    scores = torch.full((t, v), -10.0)
    scores[0, 1] = 10.0
    scores[1, 0] = 10.0
    scores[2, 1] = 10.0
    scores[3, 0] = 10.0
    log_probs = scores.log_softmax(-1)

    durs, path = ctc_forced_align(log_probs, torch.tensor([1, 1]))
    assert durs.tolist() == [1, 1]
    assert path.tolist() == [0, -1, 1, -1]


def test_model_forward_shapes():
    model = ConformerCTCModel(vocab_size=10, dim=16, heads=2, layers=1)
    mel = torch.randn(2, 40, 80)
    lengths = torch.tensor([40, 32])
    logits, out_len = model(mel, lengths)
    assert logits.shape[0] == 2
    assert logits.shape[2] == 10
    assert out_len.tolist() == [10, 8]


def test_align_with_confidence():
    from training.aligner import align_with_confidence

    t, v = 6, 3
    scores = torch.full((t, v), -10.0)
    for i, sym in enumerate([0, 1, 1, 0, 2, 0]):
        scores[i, sym] = 10.0
    log_probs = scores.log_softmax(-1)
    res = align_with_confidence(log_probs, torch.tensor([1, 1, 2]))
    assert 0 < int(res["durations"].sum()) <= t
    assert 0.0 <= res["confidence"] <= 1.0
    assert len(res["per_target_confidence"]) == 3


def test_logmel_shape():
    mel = LogMel()
    out = mel(torch.randn(2, 1600))
    assert out.shape[0] == 2
    assert out.shape[2] == 80
    assert torch.isfinite(out).all()


def test_min_ctc_length():
    assert min_ctc_length([]) == 0
    assert min_ctc_length([1]) == 1
    assert min_ctc_length([1, 2, 3]) == 3
    assert min_ctc_length([1, 1]) == 3
    assert min_ctc_length([1, 1, 1]) == 5
    assert min_ctc_length([1, 2, 1, 2]) == 4
    assert min_ctc_length([1, 1, 2, 2, 3]) == 7
    assert min_ctc_length((4, 4, 5)) == 4


def test_model_subsample_rates_and_no_dead_proj():
    mel = torch.randn(2, 40, 80)
    lengths = torch.tensor([40, 32])

    m4 = ConformerCTCModel(vocab_size=10, dim=16, heads=2, layers=1, subsample=4)
    assert not hasattr(m4, "proj")
    logits4, out_len4 = m4(mel, lengths)
    assert logits4.shape == (2, 10, 10)
    assert out_len4.tolist() == [10, 8]

    m2 = ConformerCTCModel(vocab_size=10, dim=16, heads=2, layers=1, subsample=2)
    assert not hasattr(m2, "proj")
    logits2, out_len2 = m2(mel, lengths)
    assert logits2.shape == (2, 20, 10)
    assert out_len2.tolist() == [20, 16]

    with pytest.raises(ValueError):
        ConformerCTCModel(vocab_size=10, dim=16, heads=2, layers=1, subsample=3)


def test_load_wav_resampling_antialias(tmp_path):
    sr_hi = 48000
    target_sr = 16000
    t = np.arange(sr_hi // 2, dtype=np.float32) / sr_hi
    # 12 kHz sine is above target Nyquist (8 kHz) and must be attenuated.
    high_tone = np.sin(2.0 * np.pi * 12000.0 * t).astype(np.float32)
    hi_path = tmp_path / "hi.wav"
    sf.write(hi_path, high_tone, sr_hi)

    down = load_wav(hi_path, target_sr=target_sr)
    assert down.shape == (target_sr // 2,)
    assert np.isfinite(down).all()
    in_rms = float(np.sqrt(np.mean(high_tone**2)))
    out_rms = float(np.sqrt(np.mean(down**2)))
    assert out_rms < 0.05 * in_rms

    # 1 kHz sine (well below Nyquist) should be preserved.
    low_tone = np.sin(2.0 * np.pi * 1000.0 * t).astype(np.float32)
    lo_path = tmp_path / "lo.wav"
    sf.write(lo_path, low_tone, sr_hi)
    down_lo = load_wav(lo_path, target_sr=target_sr)
    assert abs(float(np.sqrt(np.mean(down_lo**2))) / in_rms - 1.0) < 0.05

    # Upsampling and same-rate passthrough.
    up = load_wav(lo_path, target_sr=target_sr)
    lo16_path = tmp_path / "lo16.wav"
    sf.write(lo16_path, up, target_sr)
    up24 = load_wav(lo16_path, target_sr=24000)
    assert up24.shape == (12000,)
    assert np.isfinite(up24).all()
