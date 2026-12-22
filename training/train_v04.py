"""Standalone T4 GPU trainer for Chotu-TTS v0.4 predictor.

Usage:
    python training/train_v04.py --manifest out/manifest_v04.jsonl \
        --out-dir runs/v04_s1 --stage 1 --steps 5000 --amp fp16 --device cuda

Checkpoints saved to ``<out-dir>/checkpoints/ckpt_latest.pt`` and
``<out-dir>/checkpoints/ckpt_best.pt`` (on dev loss improvement).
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

from chotu_tts.models.v04_ipa.predictor import ChotuV04Predictor
from training.config import lr_scale
from training.dataset_v04 import (
    PAD_ID,
    build_batch_v04,
    compute_feature_stats,
    infer_num_speakers,
    load_manifest,
)
from training.losses import (
    delta_std_loss,
    duration_loss,
    duration_metrics,
    masked_bce_logits,
    masked_l1,
    masked_mse,
)
from training.sampling_v04 import (
    drop_voice_parts,
    phoneme_balanced_weights,
    teacher_forcing_durations,
)


def _split(rows: list[dict[str, Any]], val_fraction: float, seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if val_fraction <= 0 or len(rows) < 2:
        return rows, rows
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(rows))
    n_val = max(1, int(len(rows) * val_fraction))
    val = [rows[i] for i in idx[:n_val]]
    train = [rows[i] for i in idx[n_val:]] or val
    return train, val


def _apply_stage_freezing(model: ChotuV04Predictor, stage: int) -> list[str]:
    """Freeze parameters according to the v0.4 3-stage recipe.

    Stage 1: embeddings, voice_table, encoder, dur_head.
    Stage 2: dec_in, decoder, out_head.
    Stage 3: joint (all parameters trainable).
    """
    s1 = ("emb.", "stress_emb.", "tone_emb.", "voice_table", "encoder.", "dur_head.")
    s2 = ("dec_in.", "decoder.", "out_head.")
    for name, p in model.named_parameters():
        if stage == 1:
            p.requires_grad_(name.startswith(s1))
        elif stage == 2:
            p.requires_grad_(name.startswith(s2))
        else:
            p.requires_grad_(True)
    return [n for n, p in model.named_parameters() if p.requires_grad]


def _resolve_amp(device: str, amp: str) -> tuple[bool, torch.dtype | None, str, bool]:
    """Return (autocast_enabled, dtype, device_type, use_grad_scaler)."""
    dev_type = torch.device(device).type
    if amp == "none":
        return False, None, dev_type, False
    if amp == "fp16":
        if dev_type != "cuda":
            print(f"[amp] fp16 is only supported on CUDA; falling back to none on {dev_type}", flush=True)
            return False, None, dev_type, False
        return True, torch.float16, dev_type, True
    if amp == "bf16":
        return True, torch.bfloat16, dev_type, False
    raise ValueError(f"Unsupported --amp value: {amp!r}")


def _positions_from_durations(
    durs: torch.Tensor, starts: torch.Tensor, crop_frames: int, p_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``(p2f [B, T], pos [B, T, 6])`` on device from per-phoneme durations."""
    device = durs.device
    valid_durs = torch.where(
        p_mask > 0, durs.clamp(min=1).long(), torch.ones_like(durs, dtype=torch.long)
    )
    ends = torch.cumsum(valid_durs, dim=1)
    dur_starts = ends - valid_durs
    p_valid_len = p_mask.sum(dim=1).long().clamp(min=1)

    frames = starts.unsqueeze(1) + torch.arange(crop_frames, device=device, dtype=torch.long).unsqueeze(0)
    phon = torch.searchsorted(ends.contiguous(), frames.contiguous(), right=True)
    max_idx = (p_valid_len - 1).unsqueeze(1)
    phon = torch.minimum(phon, max_idx).clamp(min=0)

    d_start = torch.gather(dur_starts, 1, phon)
    dur_f = torch.gather(valid_durs, 1, phon).float()
    j = (frames - d_start).float().clamp(min=0.0)
    j = torch.minimum(j, (dur_f - 1.0).clamp(min=0.0))

    frac = torch.where(dur_f > 1.0, j / (dur_f - 1.0).clamp(min=1.0), torch.full_like(dur_f, 0.5))
    pos_start = j.clamp(max=10.0) / 10.0
    pos_end = (dur_f - 1.0 - j).clamp(min=0.0, max=10.0) / 10.0
    log_dur = torch.log(dur_f)
    stream_pos = torch.tanh(frames.float() / 300.0)
    pos = torch.stack([frac, frac * frac, pos_start, pos_end, log_dur, stream_pos], dim=-1)
    return phon, pos


def _maybe_init_feature_stats(predictor: ChotuV04Predictor, rows: list[dict[str, Any]]) -> None:
    """Populate default mcep/lf0 normalization buffers via streaming float64 stats."""
    mcep_is_default = (
        torch.allclose(predictor.mcep_mean, torch.zeros_like(predictor.mcep_mean))
        and torch.allclose(predictor.mcep_std, torch.ones_like(predictor.mcep_std))
    )
    lf0_is_default = (
        torch.allclose(predictor.lf0_mean, torch.tensor(5.0, device=predictor.lf0_mean.device))
        and torch.allclose(predictor.lf0_std, torch.tensor(0.35, device=predictor.lf0_std.device))
    )
    if not (mcep_is_default or lf0_is_default):
        return
    stats = compute_feature_stats(rows, min_std=1e-3)
    with torch.no_grad():
        if mcep_is_default and "mcep_mean" in stats:
            predictor.mcep_mean.copy_(
                torch.from_numpy(stats["mcep_mean"]).to(predictor.mcep_mean.device)
            )
            predictor.mcep_std.copy_(
                torch.from_numpy(stats["mcep_std"]).to(predictor.mcep_std.device)
            )
        if lf0_is_default and "lf0_mean" in stats:
            predictor.lf0_mean.fill_(float(stats["lf0_mean"]))
            predictor.lf0_std.fill_(float(stats["lf0_std"]))


def _compute_sample_probs(
    rows: list[dict[str, Any]], vocab_size: int, balance_power: float
) -> np.ndarray | None:
    if balance_power <= 0.0:
        return None
    seqs = []
    for r in rows:
        feat_path = r.get("feat_path")
        if not feat_path:
            raise ValueError(f"Manifest row {r.get('id')!r} has no 'feat_path'.")
        with np.load(feat_path) as z:
            seqs.append(np.asarray(z["ids"], dtype=np.int64))
    weights = phoneme_balanced_weights(seqs, vocab_size=vocab_size, power=balance_power).numpy().astype(np.float64)
    total = float(weights.sum())
    if not np.isfinite(total) or total <= 0.0:
        return None
    return weights / total


def _current_tf_ratio(
    step: int, total_steps: int, tf_ratio: float, tf_end: float | None
) -> float:
    if tf_end is None or total_steps <= 1:
        return tf_ratio
    alpha = min(max(step / max(total_steps - 1, 1), 0.0), 1.0)
    return tf_ratio + (tf_end - tf_ratio) * alpha


def predictor_outputs_v04(
    model: ChotuV04Predictor,
    batch: dict[str, torch.Tensor],
    voice_dropout: float = 0.0,
    tf_ratio: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Run ``ChotuV04Predictor`` forward with voice dropout and optional TF duration mixing."""
    voice_vec = model.get_voice(batch["spk"])
    voice_vec = drop_voice_parts(
        voice_vec,
        model.layout,
        p=voice_dropout,
        names=("enc_film", "dec_film"),
        training=model.training,
    )
    parts = model.split_voice(voice_vec)

    enc, log_dur = model.encode_phonemes_voice(
        batch["ids"],
        parts["enc_spk"],
        p_mask=batch["p_mask"],
        enc_sink_k=parts["sink_k"],
        enc_sink_v=parts["sink_v"],
        enc_film=parts["enc_film"],
        stress=batch.get("stress"),
        tone=batch.get("tone"),
    )

    if model.training and tf_ratio < 1.0:
        pred_durs = torch.clamp(
            torch.round(torch.exp(torch.clamp(log_dur.detach().float(), 0.0, 4.5))), min=1.0
        ).long()
        mixed_durs = teacher_forcing_durations(
            pred_durs, batch["durs"].long().clamp(min=1), ratio=tf_ratio, mask=batch["p_mask"]
        )
        p2f, pos = _positions_from_durations(
            mixed_durs, batch["starts"], batch["f_mask"].shape[1], batch["p_mask"]
        )
    else:
        p2f = batch["p2f"]
        pos = batch["pos"]

    exp_enc = torch.gather(enc, 1, p2f.unsqueeze(-1).expand(-1, -1, enc.shape[-1]))
    dec_sk, dec_sv = model._dec_sinks(parts)
    lf0, voi, mcep, bap, lat, energy = model.decode_frames_voice(
        exp_enc,
        pos.to(exp_enc.dtype),
        parts["dec_proj"],
        parts["dec_film"].view(-1, model.dec_loops, 2, model.dec_dim),
        dec_sk,
        dec_sv,
        f_mask=batch["f_mask"],
    )
    return {
        "log_dur": log_dur,
        "lf0": lf0,
        "voi": voi,
        "mcep": mcep,
        "bap": bap,
        "latent": lat,
        "energy": energy,
    }


def _loss_from_outputs(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    args: argparse.Namespace,
    mcep_std: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    out = {k: v.float() if torch.is_floating_point(v) else v for k, v in out.items()}
    f_mask = batch["f_mask"]
    l_dur = duration_loss(out["log_dur"], batch["durs"].long(), batch["p_mask"], args.dur_loss)
    if mcep_std is not None:
        scale = mcep_std.detach().to(out["mcep"].device, out["mcep"].dtype).clamp(min=1e-3)
        l_mcep = masked_l1(
            (out["mcep"] - batch["mcep"]) / scale, torch.zeros_like(out["mcep"]), f_mask
        )
    else:
        l_mcep = masked_l1(out["mcep"], batch["mcep"], f_mask)
    l_lf0 = delta_std_loss(out["lf0"], batch["lf0"], f_mask * (batch["voi"] > 0.5).float())
    l_energy = delta_std_loss(out["energy"], batch["energy"], f_mask)
    l_bap = masked_l1(out["bap"], batch["bap"], f_mask)
    l_voi = masked_bce_logits(
        out["voi"].clamp(1e-4, 1.0 - 1e-4).logit(), batch["voi"], f_mask
    )
    l_latent = masked_mse(out["latent"], torch.zeros_like(out["latent"]), f_mask)

    total = (
        args.w_dur * l_dur
        + args.w_mcep * l_mcep
        + args.w_lf0 * l_lf0
        + args.w_energy * l_energy
        + args.w_bap * l_bap
        + args.w_voi * l_voi
        + args.w_latent * l_latent
    )
    parts = {
        "dur": float(l_dur.detach()),
        "mcep": float(l_mcep.detach()),
        "lf0": float(l_lf0.detach()),
        "energy": float(l_energy.detach()),
        "bap": float(l_bap.detach()),
        "voi": float(l_voi.detach()),
        "latent": float(l_latent.detach()),
    }
    return total, parts


def _forward_loss(
    model: ChotuV04Predictor,
    batch: dict[str, torch.Tensor],
    args: argparse.Namespace,
    tf_ratio: float = 1.0,
    amp_ctx=None,
) -> tuple[torch.Tensor, dict[str, float]]:
    ctx = amp_ctx() if amp_ctx is not None else nullcontext()
    if args.stage == 1:
        with ctx:
            voice_vec = drop_voice_parts(
                model.get_voice(batch["spk"]),
                model.layout,
                p=args.voice_dropout,
                names=("enc_film",),
                training=model.training,
            )
            parts = model.split_voice(voice_vec)
            _, log_dur = model.encode_phonemes_voice(
                batch["ids"],
                parts["enc_spk"],
                p_mask=batch["p_mask"],
                enc_sink_k=parts["sink_k"],
                enc_sink_v=parts["sink_v"],
                enc_film=parts["enc_film"],
                stress=batch.get("stress"),
                tone=batch.get("tone"),
            )
        l_dur = duration_loss(log_dur.float(), batch["durs"].long(), batch["p_mask"], args.dur_loss)
        return args.w_dur * l_dur, {"dur": float(l_dur.detach())}

    with ctx:
        out = predictor_outputs_v04(
            model,
            batch,
            voice_dropout=args.voice_dropout,
            tf_ratio=tf_ratio,
        )
    return _loss_from_outputs(out, batch, args, mcep_std=model.mcep_std)


def _save_ckpt(
    path: Path,
    model: ChotuV04Predictor,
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
            "model_config": model.config(),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": opt.state_dict() if opt is not None else None,
            "train_config": {
                k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
            },
        },
        path,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train Chotu-TTS v0.4 predictor")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model-config", default=None, help="Optional JSON file with ChotuV04Predictor overrides")
    ap.add_argument("--num-speakers", type=int, default=None, help="Override auto-detected num_speakers")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--crop-frames", type=int, default=96)
    ap.add_argument(
        "--stage",
        type=int,
        choices=[1, 2, 3],
        default=3,
        help="1: emb/voice_table/encoder/dur_head; 2: dec_in/decoder/out_head; 3: joint",
    )
    ap.add_argument("--dur-loss", choices=["mse", "l1"], default="mse")
    ap.add_argument("--balance-power", type=float, default=0.5, help="Phoneme-balanced sampling power (0 = uniform)")
    ap.add_argument("--voice-dropout", type=float, default=0.1, help="Voice slice dropout probability")
    ap.add_argument("--tf-ratio", type=float, default=1.0, help="Initial teacher-forcing ratio for durations (stage 2/3)")
    ap.add_argument("--tf-end", type=float, default=None, help="Optional linear decay target for --tf-ratio")
    ap.add_argument("--w-dur", type=float, default=1.0)
    ap.add_argument("--w-mcep", type=float, default=1.0)
    ap.add_argument("--w-lf0", type=float, default=1.0)
    ap.add_argument("--w-energy", type=float, default=0.5)
    ap.add_argument("--w-bap", type=float, default=0.5)
    ap.add_argument("--w-voi", type=float, default=0.5)
    ap.add_argument("--w-latent", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-4)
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
    model_cfg: dict[str, Any] = {}
    if resume_ck is not None and resume_ck.get("model_config"):
        model_cfg = dict(resume_ck["model_config"])
    elif args.model_config:
        with Path(args.model_config).open("r", encoding="utf-8") as f:
            model_cfg = json.load(f)
    model_cfg.setdefault("pad_id", PAD_ID)
    if args.num_speakers is not None:
        model_cfg["num_speakers"] = int(args.num_speakers)
    elif "num_speakers" not in model_cfg:
        model_cfg["num_speakers"] = infer_num_speakers(rows)

    model = ChotuV04Predictor(model_cfg).to(args.device).train()
    trainable = _apply_stage_freezing(model, args.stage)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(
        f"[v0.4 stage {args.stage}] speakers={model.num_speakers} "
        f"trainable: {len(trainable)} tensors, {n_train:,}/{n_total:,} params",
        flush=True,
    )

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    start_step = 0
    lr_step_offset = 0
    best_val_loss = float("inf")

    if resume_ck is not None:
        model.load_state_dict(resume_ck["model_state_dict"])
        start_step = int(resume_ck.get("step", 0))
        prev_stage = (
            resume_ck.get("train_config", {}).get("stage")
            if isinstance(resume_ck.get("train_config"), dict)
            else None
        )
        same_stage = prev_stage is None or int(prev_stage) == args.stage
        if same_stage and resume_ck.get("optimizer_state_dict"):
            try:
                opt.load_state_dict(resume_ck["optimizer_state_dict"])
            except Exception as e:
                print(f"[resume] optimizer state skipped: {e}", flush=True)
        if not same_stage:
            lr_step_offset = start_step
            best_val_loss = float("inf")
        else:
            best_val_loss = float(resume_ck.get("best_val_loss", float("inf")))
        print(f"[resume] {args.resume} @ step {start_step} (best_val={best_val_loss:.4f})", flush=True)

    if args.stage in (2, 3):
        _maybe_init_feature_stats(model, train_rows)

    sample_probs = _compute_sample_probs(train_rows, model.vocab_size, args.balance_power)

    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    log_path = out_dir / "train_log.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)

    amp_enabled, amp_dtype, dev_type, use_scaler = _resolve_amp(args.device, args.amp)
    scaler = torch.amp.GradScaler(dev_type, enabled=True) if use_scaler else None

    def _amp_ctx():
        return torch.amp.autocast(device_type=dev_type, dtype=amp_dtype) if amp_enabled else nullcontext()

    t0 = time.perf_counter()
    for step in range(start_step, args.steps):
        scale = lr_scale(
            step - lr_step_offset,
            args.steps - lr_step_offset,
            args.warmup_steps,
            args.min_lr_ratio,
            args.lr_schedule,
        )
        for group in opt.param_groups:
            group["lr"] = args.lr * scale

        tf_ratio = _current_tf_ratio(
            step - lr_step_offset, args.steps - lr_step_offset, args.tf_ratio, args.tf_end
        )
        if sample_probs is not None:
            idxs = rng.choice(len(train_rows), size=args.batch_size, replace=True, p=sample_probs)
            batch_rows = [train_rows[int(i)] for i in idxs]
        else:
            batch_rows = [train_rows[int(rng.integers(0, len(train_rows)))] for _ in range(args.batch_size)]

        batch = build_batch_v04(batch_rows, args.crop_frames, rng, pad_id=model.pad_id)
        batch = {k: v.to(args.device) for k, v in batch.items()}
        loss, parts = _forward_loss(model, batch, args, tf_ratio=tf_ratio, amp_ctx=_amp_ctx)

        opt.zero_grad(set_to_none=True)
        if scaler is not None:
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()

        if (step + 1) % args.log_every == 0:
            rec = {
                "step": step + 1,
                "loss": round(float(loss.detach().item()), 6),
                "tf_ratio": round(tf_ratio, 4),
                "elapsed_s": round(time.perf_counter() - t0, 1),
                **parts,
            }
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            detail = " ".join(f"{k}={val:.4f}" for k, val in parts.items())
            print(f"[step {step + 1:5d}] loss={rec['loss']:.4f} {detail}", flush=True)

        if (step + 1) % args.val_every == 0 or (step + 1) == args.steps:
            model.eval()
            val_rng = np.random.default_rng(0)
            chunk_sz = max(1, args.batch_size)
            val_loss_sum = 0.0
            val_count = 0
            extra = ""
            dm_sums: dict[str, float] = {}
            with torch.inference_mode():
                for vi in range(0, len(val_rows), chunk_sz):
                    vchunk = val_rows[vi : vi + chunk_sz]
                    vb = build_batch_v04(vchunk, args.crop_frames, val_rng, pad_id=model.pad_id)
                    vb = {k: v.to(args.device) for k, v in vb.items()}
                    val_loss_t, _ = _forward_loss(model, vb, args, tf_ratio=1.0)
                    w = len(vchunk)
                    val_loss_sum += float(val_loss_t.item()) * w
                    val_count += w
                    if args.stage == 1:
                        _, ld = model.encode_phonemes(
                            vb["ids"], vb["spk"], p_mask=vb["p_mask"], stress=vb["stress"], tone=vb["tone"]
                        )
                        dm = duration_metrics(ld.float(), vb["durs"].long(), vb["p_mask"])
                        for k, v in dm.items():
                            dm_sums[k] = dm_sums.get(k, 0.0) + v * w
            val_loss = val_loss_sum / max(val_count, 1)
            if args.stage == 1 and val_count > 0:
                extra = " " + " ".join(f"{k}={v / val_count:.4f}" for k, v in dm_sums.items())
            model.train()
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                _save_ckpt(ckpt_dir / "ckpt_best.pt", model, opt, step + 1, best_val_loss, args)
                print(f"[best] step={step + 1} val_loss={val_loss:.4f} -> ckpt_best.pt", flush=True)
            else:
                print(f"[val {step + 1:5d}] loss={val_loss:.4f}{extra}", flush=True)

        budget_hit = bool(args.max_minutes) and (time.perf_counter() - t0 >= args.max_minutes * 60)
        if (step + 1) % args.save_every == 0 or (step + 1) == args.steps or budget_hit:
            _save_ckpt(ckpt_dir / "ckpt_latest.pt", model, opt, step + 1, best_val_loss, args)
            print(f"[save] {ckpt_dir / 'ckpt_latest.pt'}", flush=True)

        if budget_hit:
            print(f"[budget] {args.max_minutes} min reached at step {step + 1}; saved", flush=True)
            break

    print(f"[done] steps={args.steps} elapsed={time.perf_counter() - t0:.1f}s out={out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
