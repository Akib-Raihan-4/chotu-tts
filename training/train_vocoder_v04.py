"""Standalone T4 GPU trainer for Chotu-TTS v0.4 vocoder.

Trains ``ChotuV04Vocoder`` against ground-truth waveforms using
``MelSpectrogramLoss`` + ``MultiScaleSTFTLoss`` and the ``voc_film`` slice of a
speaker ``voice_table`` (auto-sized from manifest, overridden via
``--num-speakers``, or initialized from a predictor checkpoint via
``--init-voice-from``).

Checkpoints saved to ``<out-dir>/checkpoints/voc_latest.pt`` and
``<out-dir>/checkpoints/voc_best.pt`` (on dev loss improvement).
"""
from __future__ import annotations

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from chotu_tts.models.v04_ipa.vocoder import ChotuV04Vocoder
from chotu_tts.models.v04_ipa.voice_layout import VoiceLayout
from training.config import lr_scale
from training.dataset_v04 import (
    HOP_80HZ,
    SAMPLE_RATE,
    build_vocoder_batch_v04,
    infer_num_speakers,
    load_manifest,
)
from training.spectral_losses import MelSpectrogramLoss, MultiScaleSTFTLoss
from training.train_v04 import _resolve_amp, _split


def _extract_voc_film(
    voice_table: torch.Tensor,
    spk: torch.Tensor,
    voc_film_slice: slice,
    num_blocks: int,
    voc_dim: int,
) -> torch.Tensor:
    bsz = spk.shape[0]
    flat = voice_table[spk.reshape(-1)][..., voc_film_slice]
    return flat.view(bsz, num_blocks, 2, voc_dim)


def _save_voc_ckpt(
    path: Path,
    voc: ChotuV04Vocoder,
    voice_table: nn.Parameter,
    layout: VoiceLayout,
    predictor_cfg: dict[str, Any],
    opt: torch.optim.Optimizer | None,
    step: int,
    best_val_loss: float,
    args: argparse.Namespace,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": step,
            "best_val_loss": best_val_loss,
            "vocoder_config": voc.config(),
            "predictor_config": predictor_cfg,
            "voice_floats": layout.total,
            "vocoder_state_dict": voc.state_dict(),
            "voice_table": voice_table.detach().cpu(),
            "optimizer_state_dict": opt.state_dict() if opt is not None else None,
            "train_config": {
                k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
            },
        },
        path,
    )


def _forward_loss(
    voc: ChotuV04Vocoder,
    voice_table: torch.Tensor,
    voc_film_slice: slice,
    batch: dict[str, torch.Tensor],
    mel_loss_fn: MelSpectrogramLoss,
    stft_loss_fn: MultiScaleSTFTLoss,
    w_mel: float,
    w_stft: float,
    dev_type: str,
    amp_enabled: bool,
    amp_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, dict[str, float]] | None:
    fm = batch["f_mask"]
    t_use = int(fm.sum(dim=1).min().item())
    if t_use <= 2:
        return None
    wav_gt = batch["wav"][:, : t_use * HOP_80HZ].float()
    voc_film = _extract_voc_film(voice_table, batch["spk"], voc_film_slice, len(voc.blocks), voc.dim)

    # Keep DSP synthesis (rfft/irfft/complex/phase cumsum) in float32 even under AMP.
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        wav_pred = voc(
            batch["lf0"][:, :t_use].float(),
            batch["voi"][:, :t_use].float(),
            batch["mcep"][:, :t_use].float(),
            batch["bap"][:, :t_use].float(),
            batch["latent"][:, :t_use].float(),
            batch["energy"][:, :t_use].float(),
            voc_film.float(),
            mask=fm[:, :t_use].float(),
        ).float()

    ctx = torch.amp.autocast(device_type=dev_type, dtype=amp_dtype) if amp_enabled else nullcontext()
    with ctx:
        l_mel = mel_loss_fn(wav_pred, wav_gt)
        l_stft = stft_loss_fn(wav_pred, wav_gt)
        total = w_mel * l_mel + w_stft * l_stft
    return total, {
        "mel": float(l_mel.detach()),
        "stft": float(l_stft.detach()),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train Chotu-TTS v0.4 vocoder")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--vocoder-config", default=None, help="Optional JSON file with ChotuV04Vocoder overrides")
    ap.add_argument("--num-speakers", type=int, default=None, help="Override auto-detected num_speakers")
    ap.add_argument(
        "--init-voice-from",
        default=None,
        help="Optional v0.4 predictor checkpoint whose voice_table seeds voc_film",
    )
    ap.add_argument("--freeze-voice-table", action="store_true", help="Keep voice_table frozen during training")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--crop-frames", type=int, default=64)
    ap.add_argument("--w-mel", type=float, default=15.0)
    ap.add_argument("--w-stft", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--lr-schedule", choices=["constant", "cosine"], default="cosine")
    ap.add_argument("--warmup-steps", type=int, default=0)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--amp", choices=["none", "fp16", "bf16"], default="none")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)
    rows = load_manifest(args.manifest)
    train_rows, val_rows = _split(rows, args.val_fraction, args.seed)

    resume_ck = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    init_voice_ck = (
        torch.load(args.init_voice_from, map_location="cpu", weights_only=False)
        if args.init_voice_from
        else None
    )

    voc_cfg: dict[str, Any] = {}
    if resume_ck is not None and resume_ck.get("vocoder_config"):
        voc_cfg = dict(resume_ck["vocoder_config"])
    elif args.vocoder_config:
        with Path(args.vocoder_config).open("r", encoding="utf-8") as f:
            voc_cfg = json.load(f)

    predictor_cfg: dict[str, Any] = {}
    if resume_ck is not None and resume_ck.get("predictor_config"):
        predictor_cfg = dict(resume_ck["predictor_config"])
    elif init_voice_ck is not None and init_voice_ck.get("model_config"):
        predictor_cfg = dict(init_voice_ck["model_config"])

    voc = ChotuV04Vocoder(voc_cfg).to(args.device).train()
    layout = VoiceLayout.from_config(predictor_cfg, voc.config())
    voc_film_slice = layout.slices()["voc_film"]

    init_vt: torch.Tensor | None = None
    if resume_ck is not None and "voice_table" in resume_ck:
        init_vt = resume_ck["voice_table"]
    elif init_voice_ck is not None:
        sd = init_voice_ck.get("model_state_dict") or {}
        if "voice_table" in sd:
            init_vt = sd["voice_table"]
        elif "voice_table" in init_voice_ck:
            init_vt = init_voice_ck["voice_table"]
        if init_vt is None:
            raise KeyError(f"{args.init_voice_from}: no voice_table found")

    if init_vt is not None:
        num_speakers = (
            int(args.num_speakers) if args.num_speakers is not None else int(init_vt.shape[0])
        )
        if init_vt.shape[-1] != layout.total:
            raise ValueError(
                f"voice_table width {init_vt.shape[-1]} != layout.total {layout.total}"
            )
        vt_data = torch.randn(num_speakers, layout.total, dtype=torch.float32) * 0.05
        n_copy = min(num_speakers, int(init_vt.shape[0]))
        vt_data[:n_copy] = init_vt[:n_copy].float()
    else:
        num_speakers = (
            int(args.num_speakers) if args.num_speakers is not None else infer_num_speakers(rows)
        )
        vt_data = torch.randn(num_speakers, layout.total, dtype=torch.float32) * 0.05

    voice_table = nn.Parameter(
        vt_data.to(args.device), requires_grad=not args.freeze_voice_table
    )

    params = list(voc.parameters())
    if voice_table.requires_grad:
        params.append(voice_table)
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.8, 0.99), weight_decay=args.weight_decay)

    start_step = 0
    best_val_loss = float("inf")
    if resume_ck is not None:
        voc.load_state_dict(resume_ck["vocoder_state_dict"])
        if resume_ck.get("optimizer_state_dict"):
            try:
                opt.load_state_dict(resume_ck["optimizer_state_dict"])
            except Exception as e:
                print(f"[resume] optimizer state skipped: {e}", flush=True)
        start_step = int(resume_ck.get("step", 0))
        best_val_loss = float(resume_ck.get("best_val_loss", float("inf")))
        print(f"[resume] {args.resume} @ step {start_step} (best_val={best_val_loss:.4f})", flush=True)

    mel_loss_fn = MelSpectrogramLoss(sample_rate=SAMPLE_RATE).to(args.device)
    stft_loss_fn = MultiScaleSTFTLoss().to(args.device)

    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    log_path = out_dir / "train_log.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)

    amp_enabled, amp_dtype, dev_type, use_scaler = _resolve_amp(args.device, args.amp)
    scaler = torch.amp.GradScaler(dev_type, enabled=True) if use_scaler else None

    print(
        f"[v0.4 vocoder] speakers={num_speakers} voice_floats={layout.total} "
        f"trainable_params={sum(p.numel() for p in params):,} amp={args.amp}",
        flush=True,
    )

    t0 = time.perf_counter()
    for step in range(start_step, args.steps):
        scale = lr_scale(step, args.steps, args.warmup_steps, args.min_lr_ratio, args.lr_schedule)
        for group in opt.param_groups:
            group["lr"] = args.lr * scale

        batch_rows = [
            train_rows[int(rng.integers(0, len(train_rows)))] for _ in range(args.batch_size)
        ]
        batch = build_vocoder_batch_v04(batch_rows, args.crop_frames, rng, n_latent=voc.latent_dim)
        batch = {k: v.to(args.device) for k, v in batch.items()}

        res = _forward_loss(
            voc,
            voice_table,
            voc_film_slice,
            batch,
            mel_loss_fn,
            stft_loss_fn,
            args.w_mel,
            args.w_stft,
            dev_type,
            amp_enabled,
            amp_dtype,
        )
        if res is None:
            continue
        loss, parts = res

        opt.zero_grad(set_to_none=True)
        if scaler is not None:
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            opt.step()

        if (step + 1) % args.log_every == 0:
            rec = {
                "step": step + 1,
                "loss": round(float(loss.detach().item()), 6),
                "elapsed_s": round(time.perf_counter() - t0, 1),
                **parts,
            }
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"[step {step + 1:5d}] loss={rec['loss']:.4f} "
                f"mel={parts['mel']:.4f} stft={parts['stft']:.4f}",
                flush=True,
            )

        if (step + 1) % args.val_every == 0 or (step + 1) == args.steps:
            voc.eval()
            val_rng = np.random.default_rng(0)
            chunk_sz = max(1, args.batch_size)
            val_loss_sum = 0.0
            val_count = 0
            with torch.inference_mode():
                for vi in range(0, len(val_rows), chunk_sz):
                    vchunk = val_rows[vi : vi + chunk_sz]
                    vb = build_vocoder_batch_v04(
                        vchunk, args.crop_frames, val_rng, n_latent=voc.latent_dim
                    )
                    vb = {k: v.to(args.device) for k, v in vb.items()}
                    vres = _forward_loss(
                        voc,
                        voice_table,
                        voc_film_slice,
                        vb,
                        mel_loss_fn,
                        stft_loss_fn,
                        args.w_mel,
                        args.w_stft,
                        dev_type,
                        False,
                        None,
                    )
                    if vres is not None:
                        w = len(vchunk)
                        val_loss_sum += float(vres[0].item()) * w
                        val_count += w
            voc.train()
            if val_count > 0:
                val_loss = val_loss_sum / val_count
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    _save_voc_ckpt(
                        ckpt_dir / "voc_best.pt",
                        voc,
                        voice_table,
                        layout,
                        predictor_cfg,
                        opt,
                        step + 1,
                        best_val_loss,
                        args,
                    )
                    print(f"[best] step={step + 1} val_loss={val_loss:.4f} -> voc_best.pt", flush=True)
                else:
                    print(f"[val {step + 1:5d}] loss={val_loss:.4f}", flush=True)

        budget_hit = bool(args.max_minutes) and (time.perf_counter() - t0 >= args.max_minutes * 60)
        if (step + 1) % args.save_every == 0 or (step + 1) == args.steps or budget_hit:
            _save_voc_ckpt(
                ckpt_dir / "voc_latest.pt",
                voc,
                voice_table,
                layout,
                predictor_cfg,
                opt,
                step + 1,
                best_val_loss,
                args,
            )
            print(f"[save] {ckpt_dir / 'voc_latest.pt'}", flush=True)

        if budget_hit:
            print(f"[budget] {args.max_minutes} min reached at step {step + 1}; saved", flush=True)
            break

    print(f"[done] steps={args.steps} elapsed={time.perf_counter() - t0:.1f}s out={out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
