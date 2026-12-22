from __future__ import annotations

import torch

from chotu_tts.models.v04_ipa import VoiceLayout
from training.sampling_v04 import (
    drop_voice_parts,
    phoneme_balanced_weights,
    teacher_forcing_durations,
)
from training.spectral_losses import MelSpectrogramLoss, MultiScaleSTFTLoss


def test_spectral_losses_zero_on_identical_and_positive_otherwise():
    torch.manual_seed(0)
    x = torch.randn(2, 2400) * 0.1
    z = torch.randn(2, 2400) * 0.1
    mel = MelSpectrogramLoss()
    stft = MultiScaleSTFTLoss()
    assert float(mel(x, x.clone())) < 1e-6
    assert float(stft(x, x.clone())) < 1e-6
    for loss in (mel(x, z), stft(x, z)):
        assert torch.isfinite(loss)
        assert float(loss) > 0.0


def test_phoneme_balanced_weights_upweight_rare_phonemes():
    seqs = [[1, 1, 1, 1], [1, 2]]
    w = phoneme_balanced_weights(seqs, vocab_size=3, power=1.0)
    assert w.shape == (2,)
    assert w[1] > w[0]


def test_voice_dropout_only_touches_requested_slices():
    layout = VoiceLayout.from_config()
    voice = torch.ones(1, layout.total)
    out = drop_voice_parts(voice, layout, p=1.0, training=True)
    sl = layout.slices()
    assert out[..., sl["dec_film"]].abs().sum() == 0
    assert out[..., sl["enc_film"]].abs().sum() == 0
    assert out[..., sl["voc_film"]].abs().sum() == 0
    assert out[..., sl["enc_spk"]].abs().sum() > 0
    untouched = drop_voice_parts(voice, layout, p=1.0, training=False)
    assert torch.equal(untouched, voice)


def test_teacher_forcing_durations_endpoints():
    gt = torch.full((4,), 5)
    pred = torch.zeros(4)
    assert torch.equal(teacher_forcing_durations(pred, gt, ratio=1.0), gt)
    assert torch.equal(teacher_forcing_durations(pred, gt, ratio=0.0), pred)
