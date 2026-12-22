"""Generate an eSpeak NG synthetic corpus with exact phoneme labels.

Each sentence is synthesized with eSpeak and the phoneme-event callback gives
the exact phoneme sequence and per-phoneme timings - free labels for training
the CTC aligner.

Text sources: a plain ``.txt`` (one sentence per line), a ``.csv`` with a
``text`` column, a ``.jsonl`` with a ``text`` field, or an eSpeak
``dictsource/<lang>_list`` word list (words are chunked into sentences).

Usage::

    python scripts/gen_espeak_corpus.py --lang en-us \
        --texts /root/espeak-ng/dictsource/en_list \
        --out-dir .local/espeak_corpus/en-us --max-sentences 200
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import wave
from pathlib import Path

import numpy as np

from chotu_tts.cli.espeak_durations import (
    set_parameters,
    shutdown,
    synthesize_with_durations,
)
from chotu_tts.models.v04_ipa.prosody import split_prosody


def load_texts(path: Path) -> tuple[list[str], bool]:
    """Return (texts, is_word_list)."""
    suffix = path.suffix.lower()
    if path.name.endswith("_list"):
        words = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            word = line.split()[0]
            if word.startswith("_") or not any(ch.isalpha() for ch in word):
                continue
            words.append(word)
        return words, True
    if suffix == ".csv":
        with path.open(encoding="utf-8", newline="") as f:
            rows = [row["text"] for row in csv.DictReader(f) if row.get("text")]
        return rows, False
    if suffix == ".jsonl":
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line)["text"])
        return rows, False
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()], False


def chunk_words(words: list[str], per_sentence: int) -> list[str]:
    return [" ".join(words[i : i + per_sentence]) for i in range(0, len(words), per_sentence)]


def write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, help="eSpeak language code, e.g. en-us, hi, de")
    ap.add_argument("--texts", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-sentences", type=int, default=200)
    ap.add_argument("--words-per-sentence", type=int, default=12)
    ap.add_argument("--dev-frac", type=float, default=0.1)
    ap.add_argument("--min-dur", type=float, default=0.4)
    ap.add_argument("--max-dur", type=float, default=20.0)
    ap.add_argument("--rate", type=int, default=175)
    ap.add_argument("--pitch", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    texts, is_words = load_texts(Path(args.texts))
    if is_words:
        texts = chunk_words(texts, args.words_per_sentence)
    rng = random.Random(args.seed)
    rng.shuffle(texts)
    texts = texts[: args.max_sentences]

    out_dir = Path(args.out_dir)
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    set_parameters(rate=args.rate, pitch=args.pitch)
    labels = []
    dev_every = max(1, int(round(1.0 / args.dev_frac))) if args.dev_frac > 0 else 0
    try:
        for i, text in enumerate(texts):
            audio, sample_rate, segs = synthesize_with_durations(text, args.lang)
            dur_s = audio.size / sample_rate
            if not segs or not (args.min_dur <= dur_s <= args.max_dur):
                continue
            uid = f"{args.lang.replace('-', '_')}_{i:05d}"
            write_wav(wav_dir / f"{uid}.wav", audio, sample_rate)
            ipa = "".join(s["phoneme"] for s in segs)
            base, stress, tone = split_prosody(ipa)
            labels.append(
                {
                    "id": uid,
                    "lang": args.lang,
                    "split": "dev" if dev_every and i % dev_every == 0 else "train",
                    "text": text,
                    "wav": str(wav_dir / f"{uid}.wav"),
                    "sample_rate": sample_rate,
                    "n_samples": int(audio.size),
                    "dur_s": round(dur_s, 3),
                    "ipa": ipa,
                    "base_ipa": base,
                    "phonemes": [s["phoneme"] for s in segs],
                    "dur_ms": [s["dur_ms"] for s in segs],
                    "dur_frames": [s["dur_frames"] for s in segs],
                    "stress_ids": stress,
                    "tone_ids": tone,
                }
            )
            if (i + 1) % 25 == 0:
                print(f"{i + 1}/{len(texts)} sentences, {sum(r['dur_s'] for r in labels):.1f}s")
    finally:
        shutdown()

    (out_dir / "labels.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in labels) + ("\n" if labels else ""),
        encoding="utf-8",
    )
    total_s = sum(r["dur_s"] for r in labels)
    print(
        f"{args.lang}: {len(labels)} sentences, {total_s / 60:.2f} min, "
        f"{len(set(''.join(r['ipa'] for r in labels)))} distinct IPA chars -> {out_dir}"
    )


if __name__ == "__main__":
    main()
