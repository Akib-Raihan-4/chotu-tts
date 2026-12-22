"""v0.4 training utilities: coverage-aware sampling and voice regularization."""

from __future__ import annotations

import torch

from chotu_tts.models.v04_ipa.voice_layout import VoiceLayout


def phoneme_balanced_weights(
    token_seqs: list[torch.Tensor] | list[list[int]],
    vocab_size: int | None = None,
    power: float = 0.5,
) -> torch.Tensor:
    """Per-sample weights inversely proportional to phoneme frequency.

    Rare phonemes (õ, ɧ, ʦ, ɗ, ...) get up-weighted so multilingual batches
    are not dominated by schwa and the handful of universal characters.
    ``power=0`` is uniform, ``power=1`` fully balances.
    """
    if not token_seqs:
        return torch.empty(0)
    flat = torch.cat([torch.as_tensor(s, dtype=torch.long).reshape(-1) for s in token_seqs])
    n = int(vocab_size) if vocab_size is not None else int(flat.max().item()) + 1
    counts = torch.bincount(flat, minlength=n).clamp(min=1).to(torch.float32)
    per_token = counts.pow(-power)
    return torch.stack(
        [per_token[torch.as_tensor(s, dtype=torch.long).reshape(-1)].mean() for s in token_seqs]
    )


def drop_voice_parts(
    voice_vec: torch.Tensor,
    layout: VoiceLayout,
    p: float = 0.1,
    names: tuple[str, ...] = ("enc_film", "dec_film", "voc_film"),
    training: bool = True,
) -> torch.Tensor:
    """Randomly zero whole voice slices (voice dropout) during training."""
    if not training or p <= 0.0:
        return voice_vec
    out = voice_vec.clone()
    for name in names:
        if torch.rand(()) < p:
            out[..., layout.slices()[name]] = 0.0
    return out


def teacher_forcing_durations(
    pred_durs: torch.Tensor,
    gt_durs: torch.Tensor,
    ratio: float = 0.5,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mix ground-truth and predicted durations (per position).

    Use ``ratio=1`` early in stage 1, then decay it so the expansion sees the
    same distribution at inference time.
    """
    if ratio <= 0.0:
        return pred_durs
    choose_gt = torch.rand_like(gt_durs.to(torch.float32)) < ratio
    if mask is not None:
        choose_gt = choose_gt & (mask > 0)
    return torch.where(choose_gt, gt_durs, pred_durs)
