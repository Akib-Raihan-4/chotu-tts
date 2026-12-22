from __future__ import annotations

import torch

from chotu_tts.models.v04_ipa import ChotuV04Predictor, ChotuV04Vocoder, VoiceLayout

TINY_VOC = {
    "dim": 16,
    "mid_dim": 32,
    "head_mid": 8,
    "latent_dim": 8,
    "lookahead": 1,
}

TINY_PRED = {
    "voice_dim": 16,
    "enc_dim": 16,
    "enc_heads": 2,
    "enc_loops": 2,
    "enc_window": 4,
    "enc_lookahead": 1,
    "dec_dim": 16,
    "dec_heads": 2,
    "dec_loops": 2,
    "dec_window": 4,
    "dec_lookahead": 1,
    "n_mcep": 12,
    "n_bap": 3,
    "n_latent": 4,
    "vocoder": TINY_VOC,
}


def test_default_voice_layout_is_5312_floats():
    layout = VoiceLayout.from_config()
    assert layout.total == 5312
    assert layout.nbytes_fp32 == 21248
    assert layout.nbytes_fp16 == 10624
    assert layout.slices()["sink_k"].stop == layout.slices()["sink_v"].start
    assert layout.slices()["sink_v"].stop == 5312


def test_voice_layout_pack_unpack_roundtrip():
    layout = VoiceLayout.from_config(TINY_PRED, TINY_VOC)
    parts = {name: torch.randn(2, getattr(layout, name)) for name in layout.slices()}
    packed = layout.pack(**parts)
    assert packed.shape == (2, layout.total)
    out = layout.unpack(packed)
    for name in parts:
        torch.testing.assert_close(out[name], parts[name])


def test_voice_layout_compression():
    layout = VoiceLayout.from_config()
    voice = torch.randn(3, layout.total)

    half = layout.from_fp16(layout.to_fp16(voice))
    torch.testing.assert_close(half, voice, atol=2e-3, rtol=1e-3)

    codes, scales = layout.quantize_int8(voice)
    assert codes.dtype == torch.int8
    assert scales.shape == (len(layout.slices()),)
    deq = layout.dequantize_int8(codes, scales)
    assert (deq - voice).abs().max() < 0.05


def test_split_prosody():
    from chotu_tts.models.v04_ipa.prosody import split_prosody

    base, stress, tone = split_prosody("həlˈoʊ wɜːld˥")
    assert base == "həloʊ wɜːld"
    assert stress == [0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0]
    assert tone[-1] == 1
    assert sum(tone) == 1


def test_predictor_forward_and_voice_paths():
    torch.manual_seed(0)
    pred = ChotuV04Predictor(TINY_PRED).eval()
    ids = torch.randint(1, 180, (1, 8))
    spk = torch.zeros(1, dtype=torch.long)
    voice = torch.randn(1, pred.layout.total) * 0.1

    with torch.inference_mode():
        enc, log_dur = pred.encode_phonemes(ids, spk)
        assert enc.shape == (1, 8, 16)
        assert log_dur.shape == (1, 8)

        durs = torch.tensor([3, 4, 2, 5, 3, 3, 4, 2])
        exp_enc, pos = pred.build_expansion_single(enc, durs)
        t = int(durs.sum())
        out = pred.decode_frames(exp_enc, pos, spk)
        for x in out:
            assert torch.isfinite(x).all()

        durs2, lf0, voi, mcep, bap, lat, energy = pred.infer_from_voice(ids, voice)
        assert durs2.shape == (8,)
        assert lf0.shape == (1, int(durs2.sum()))
        assert mcep.shape[-1] == pred.n_mcep


def test_vocoder_forward_and_stream_parity():
    torch.manual_seed(1)
    voc = ChotuV04Vocoder(TINY_VOC).eval()
    t = 10
    lat_dim = TINY_VOC["latent_dim"]
    lf0 = torch.randn(1, t) * 0.1 + 5.0
    voi = torch.rand(1, t)
    mcep = torch.randn(1, t, 48) * 0.1
    bap = torch.rand(1, t, 5)
    lat = torch.randn(1, t, lat_dim) * 0.1
    energy = torch.randn(1, t) * 0.1
    film = torch.randn(1, len(voc.blocks), 2, voc.dim) * 0.1

    with torch.inference_mode():
        full = voc(lf0, voi, mcep, bap, lat, energy, film)
        assert full.shape == (1, t * 300)
        assert torch.isfinite(full).all()

        feat = torch.cat(
            [
                ((lf0 - 5.2) * 2.5).unsqueeze(-1),
                voi.unsqueeze(-1),
                mcep * 0.25,
                bap,
                lat,
                energy.unsqueeze(-1),
            ],
            dim=-1,
        ).transpose(1, 2)
        feat_pad = torch.nn.functional.pad(feat, (0, 1), mode="constant", value=0.0)
        states = voc.init_states(1)
        streamed, *_ = voc.forward_stream(
            lf0, voi, mcep, bap, lat, energy, film, *states, feat_pad[:, :, t : t + 1]
        )
        torch.testing.assert_close(streamed, full, atol=1e-5, rtol=1e-5)


def _voc_args(t: int, latent_dim: int):
    return (
        torch.randn(1, t) * 0.1 + 5.0,
        torch.rand(1, t),
        torch.randn(1, t, 48) * 0.1,
        torch.rand(1, t, 5),
        torch.randn(1, t, latent_dim) * 0.1,
        torch.randn(1, t) * 0.1,
    )


def test_vocoder_mask_and_zero_lookahead():
    import pytest

    torch.manual_seed(3)
    voc = ChotuV04Vocoder({**TINY_VOC, "lookahead": 0}).eval()
    t = 8
    args = _voc_args(t, TINY_VOC["latent_dim"])
    film = torch.randn(1, len(voc.blocks), 2, voc.dim) * 0.1
    mask = torch.ones(1, t)
    mask[:, t // 2 :] = 0.0

    with torch.inference_mode():
        out = voc(*args, film, mask=mask)
        assert out.shape == (1, t * 300)
        assert out[..., (t // 2) * 300 :].abs().sum() == 0
        assert out[..., : (t // 2) * 300].abs().sum() > 0

        states = voc.init_states(1)
        next_x = torch.zeros(1, voc.in_dim, 1)
        chunk, *_ = voc.forward_stream(*args, film, *states, next_x)
        assert chunk.shape == (1, t * 300)
        assert torch.isfinite(chunk).all()

    with pytest.raises(ValueError):
        ChotuV04Vocoder({**TINY_VOC, "lookahead": 5})
    with pytest.raises(ValueError):
        bad = ChotuV04Vocoder(TINY_VOC).eval()
        bad(*_voc_args(t, TINY_VOC["latent_dim"]), torch.zeros(1, 3, 2, bad.dim))


def test_predictor_default_pad_id_and_config_roundtrip():
    pred = ChotuV04Predictor({**TINY_PRED, "dur_hidden": 64})
    assert pred.pad_id == 2
    cfg = pred.config()
    assert cfg["pad_id"] == 2
    assert cfg["dur_hidden"] == 64
    assert cfg["vocoder"] == TINY_VOC

    pred2 = ChotuV04Predictor(cfg)
    assert pred2.dur_hidden == 64
    assert pred2.pad_id == 2
    assert pred2.layout == pred.layout

    pred_none_voc = ChotuV04Predictor({**TINY_PRED, "vocoder": None})
    assert pred_none_voc.config()["vocoder"] == {}


def test_conformer_block_respects_mask():
    from chotu_tts.models.v04_ipa.predictor import ConformerBlock

    torch.manual_seed(7)
    x1 = torch.randn(2, 20, 16)
    x2 = x1.clone()
    x2[:, 10:, :] = torch.randn(2, 10, 16) * 100.0
    mask = torch.zeros(2, 20, dtype=torch.bool)
    mask[:, :10] = True

    block = ConformerBlock(dim=16, heads=2, kernel_size=15)
    for m in block.modules():
        if hasattr(m, "bias") and m.bias is not None:
            torch.nn.init.normal_(m.bias, mean=0.5, std=0.5)
    x_short = x1[:, :10, :]
    m_short = mask[:, :10]
    for mode in (False, True):
        block.train(mode)
        out1 = block(x1, mask=mask)
        out2 = block(x2, mask=mask)
        out_short = block(x_short, mask=m_short)
        torch.testing.assert_close(out1[:, :10], out2[:, :10], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(out1[:, :10], out_short, atol=1e-6, rtol=1e-6)
        assert out1[:, 10:].abs().sum() == 0
        assert out2[:, 10:].abs().sum() == 0


def test_voice_layout_and_predictor_multi_sinks():
    cfg = {**TINY_PRED, "enc_sinks": 2, "dec_sinks": 3}
    layout = VoiceLayout.from_config(cfg, TINY_VOC)
    expected_sink = (
        cfg["enc_loops"] * cfg["enc_sinks"] * cfg["enc_dim"]
        + cfg["dec_loops"] * cfg["dec_sinks"] * cfg["dec_dim"]
    )
    assert layout.sink_k == expected_sink
    assert layout.sink_v == expected_sink

    torch.manual_seed(9)
    pred = ChotuV04Predictor(cfg).eval()
    assert pred.layout.total == layout.total
    ids = torch.randint(3, 180, (1, 6))
    voice = torch.randn(1, pred.layout.total) * 0.1
    with torch.inference_mode():
        durs, lf0, voi, mcep, bap, lat, energy = pred.infer_from_voice(ids, voice)
        assert durs.shape == (6,)
        assert lf0.shape == (1, int(durs.sum()))
        assert torch.isfinite(mcep).all()
