"""Build aligner labels for a real-audio directory from a text list.

eSpeak supplies the transcript's phoneme sequence (weak supervision); the
audio is the real recording. Useful for fine-tuning the synthetic-trained
aligner on real speech.

Usage::

    python scripts/make_real_labels.py --texts /root/data_lj/texts.json \
        --wav-dir /root/data_lj --wav-pattern "v_{i:02d}.wav" \
        --lang en-us --out .local/real_labels/lj.jsonl --repeat 10 --dev-every 3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from phonemizer import phonemize
from phonemizer.backend.espeak.wrapper import EspeakWrapper

try:
    import espeakng_loader

    EspeakWrapper.set_library(espeakng_loader.get_library_path())
    if hasattr(EspeakWrapper, "set_data_path"):
        EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
except ImportError:
    pass

from chotu_tts.models.v04_ipa.prosody import split_prosody


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", required=True, help="JSON list of strings, or JSONL with a text field")
    ap.add_argument("--wav-dir", required=True)
    ap.add_argument("--wav-pattern", default="v_{i:02d}.wav")
    ap.add_argument("--lang", default="en-us")
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeat", type=int, default=1, help="duplicate rows to upweight real data")
    ap.add_argument("--dev-every", type=int, default=0, help="every Nth row goes to dev (0 = none)")
    args = ap.parse_args()

    path = Path(args.texts)
    if path.suffix == ".jsonl":
        texts = [json.loads(line)["text"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        texts = json.loads(path.read_text(encoding="utf-8"))

    wav_dir = Path(args.wav_dir)
    rows = []
    matched = 0
    for i, text in enumerate(texts):
        wav = wav_dir / args.wav_pattern.format(i=i)
        if not wav.exists():
            continue
        ipa = phonemize(text, language=args.lang, backend="espeak", strip=True)
        base, stress, tone = split_prosody(ipa)
        if not base.strip():
            continue
        matched += 1
        split = "dev" if args.dev_every and i % args.dev_every == 0 else "train"
        reps = args.repeat if split == "train" else 1
        for rep in range(reps):
            rows.append(
                {
                    "id": f"{wav.stem}_{rep:02d}",
                    "lang": args.lang,
                    "split": split,
                    "text": text,
                    "wav": str(wav),
                    "ipa": ipa,
                    "base_ipa": base,
                    "stress_ids": stress,
                    "tone_ids": tone,
                }
            )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    n_train = sum(1 for r in rows if r["split"] == "train")
    n_dev = sum(1 for r in rows if r["split"] == "dev")
    print(f"wrote {len(rows)} rows (train={n_train}, dev={n_dev}, {len(texts)} texts, {matched} matched) to {out}")


if __name__ == "__main__":
    main()
