"""Train the character-level CTC Conformer aligner on eSpeak corpus labels.

Usage::

    OMP_NUM_THREADS=8 python training/train_aligner.py \
        --labels .local/espeak_corpus/en-us/labels.jsonl \
                 .local/espeak_corpus/hi/labels.jsonl \
        --out-dir runs/v04_aligner --steps 2000 --device cpu
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.aligner import ConformerCTCModel, LogMel, load_corpus_labels, load_wav, min_ctc_length


def build_charset(vocab_path: str | Path) -> list[str]:
    vocab = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
    skip = {"BOS", "EOS", "PAD"}
    return sorted(c for c in vocab if c not in skip and not c.startswith("reserved_"))


class Corpus(torch.utils.data.Dataset):
    def __init__(self, rows: list[dict], char_to_id: dict[str, int], sample_rate: int):
        self.rows = []
        for r in rows:
            target = [char_to_id[c] for c in r.get("base_ipa", "") if c in char_to_id]
            if target and Path(r["wav"]).exists():
                self.rows.append((r["wav"], target))
        self.sample_rate = sample_rate

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        wav_path, target = self.rows[i]
        wav = load_wav(wav_path, self.sample_rate)
        return torch.from_numpy(wav), torch.tensor(target, dtype=torch.long)


def collate(batch):
    wavs, targets = zip(*batch)
    lengths = torch.tensor([w.numel() for w in wavs], dtype=torch.long)
    wavs = torch.nn.utils.rnn.pad_sequence(wavs, batch_first=True)
    tgt_len = torch.tensor([t.numel() for t in targets], dtype=torch.long)
    return wavs, lengths, torch.cat(targets), tgt_len


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--vocab", default="data/vocab_v04.json")
    ap.add_argument("--out-dir", default="runs/v04_aligner")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dim", type=int, default=144)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--kernel-size", type=int, default=15)
    ap.add_argument("--n-mels", type=int, default=80)
    ap.add_argument("--subsample", type=int, default=2, choices=[2, 4])
    ap.add_argument("--sample-rate", type=int, default=16000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None, help="checkpoint to fine-tune from")
    ap.add_argument("--log-every", type=int, default=50)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)

    chars = build_charset(args.vocab)
    char_to_id = {c: i + 1 for i, c in enumerate(chars)}  # 0 is CTC blank
    rows = load_corpus_labels(args.labels)
    train_rows = [r for r in rows if r.get("split", "train") == "train"]
    dev_rows = [r for r in rows if r.get("split") == "dev"]
    train_ds = Corpus(train_rows, char_to_id, args.sample_rate)
    dev_ds = Corpus(dev_rows, char_to_id, args.sample_rate)
    if len(dev_ds) == 0:
        print("WARNING: no split=='dev' rows found; skipping dev evaluation.", flush=True)

    init_ckpt = None
    subsample = args.subsample
    n_mels = args.n_mels
    kernel_size = args.kernel_size
    if args.init:
        init_ckpt = torch.load(args.init, map_location="cpu", weights_only=False)
        if init_ckpt.get("charset") != chars:
            raise SystemExit("checkpoint charset does not match the current vocabulary")
        ckpt_cfg = init_ckpt.get("model_config") or {}
        ckpt_sub = int(ckpt_cfg.get("subsample", 4))
        ckpt_mels = int(ckpt_cfg.get("n_mels", n_mels))
        ckpt_ks = int(ckpt_cfg.get("kernel_size", kernel_size))
        if (ckpt_sub, ckpt_mels, ckpt_ks) != (subsample, n_mels, kernel_size):
            print(
                f"WARNING: adopting init checkpoint architecture "
                f"(subsample={ckpt_sub}, n_mels={ckpt_mels}, kernel_size={ckpt_ks}) "
                f"instead of CLI (subsample={subsample}, n_mels={n_mels}, kernel_size={kernel_size})",
                flush=True,
            )
            subsample, n_mels, kernel_size = ckpt_sub, ckpt_mels, ckpt_ks

    mel = LogMel(sample_rate=args.sample_rate, n_mels=n_mels).to(device)
    model = ConformerCTCModel(
        vocab_size=len(chars) + 1,
        dim=args.dim,
        heads=args.heads,
        layers=args.layers,
        kernel_size=kernel_size,
        n_mels=n_mels,
        subsample=subsample,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    if init_ckpt is not None:
        model.load_state_dict(init_ckpt["state_dict"])
        print(f"initialized from {args.init} (step {init_ckpt.get('step')})")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "charset.json").write_text(json.dumps(chars, ensure_ascii=False), encoding="utf-8")

    def run_batch(batch, train: bool):
        wavs, lengths, targets, tgt_len = batch
        wavs, lengths = wavs.to(device), lengths.to(device)
        targets, tgt_len = targets.to(device), tgt_len.to(device)
        feats = mel(wavs)
        mel_lengths = (lengths // mel.hop) + 1
        logits, out_len = model(feats, mel_lengths)
        offsets = torch.cat([torch.zeros(1, dtype=torch.long, device=tgt_len.device), tgt_len.cumsum(0)])
        min_lens = torch.tensor(
            [min_ctc_length(targets[offsets[i] : offsets[i + 1]].tolist()) for i in range(tgt_len.numel())],
            dtype=out_len.dtype,
            device=out_len.device,
        )
        keep = out_len >= min_lens
        if not bool(keep.any()):
            return None
        log_probs = logits.log_softmax(-1).transpose(0, 1)
        if not bool(keep.all()):
            idxs = keep.nonzero().flatten().tolist()
            targets = torch.cat([targets[offsets[i] : offsets[i + 1]] for i in idxs])
            log_probs = log_probs[:, keep]
            tgt_len = tgt_len[keep]
            out_len = out_len[keep]
        loss = F.ctc_loss(
            log_probs, targets, out_len, tgt_len, blank=0, zero_infinity=True
        )
        if train:
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        return float(loss.detach())

    def get_batch(ds):
        idx = [random.randrange(len(ds)) for _ in range(min(args.batch, len(ds)))]
        return collate([ds[i] for i in idx])

    model.train()
    running = 0.0
    ran = 0
    best_dev_loss = float("inf")
    model_config = {
        "vocab_size": len(chars) + 1,
        "dim": args.dim,
        "heads": args.heads,
        "layers": args.layers,
        "kernel_size": kernel_size,
        "n_mels": n_mels,
        "subsample": subsample,
    }
    for step in range(1, args.steps + 1):
        loss = run_batch(get_batch(train_ds), train=True)
        if loss is not None:
            running += loss
            ran += 1
        if step % args.log_every == 0:
            train_loss = running / max(ran, 1)
            running = 0.0
            ran = 0
            dev = None
            if len(dev_ds) > 0:
                model.eval()
                with torch.inference_mode():
                    dev_losses = [
                        v
                        for v in (run_batch(get_batch(dev_ds), train=False) for _ in range(5))
                        if v is not None
                    ]
                if dev_losses:
                    dev = sum(dev_losses) / len(dev_losses)
                model.train()
            if dev is not None:
                print(f"step {step:5d}  train {train_loss:.4f}  dev {dev:.4f}", flush=True)
            else:
                print(f"step {step:5d}  train {train_loss:.4f}  dev n/a", flush=True)
            ckpt = {
                "model_config": model_config,
                "charset": chars,
                "state_dict": model.state_dict(),
                "step": step,
            }
            if dev is not None:
                ckpt["dev_loss"] = dev
            torch.save(ckpt, out_dir / "aligner_latest.pt")
            if dev is not None and dev < best_dev_loss:
                best_dev_loss = dev
                torch.save(ckpt, out_dir / "aligner_best.pt")

    print(f"train sentences {len(train_ds)}  dev sentences {len(dev_ds)}  charset {len(chars)}")


if __name__ == "__main__":
    main()
