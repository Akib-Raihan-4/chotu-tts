"""Convert forced-alignment TextGrids into per-phoneme 80 Hz durations.

The aligner (e.g. Montreal Forced Aligner) gives time intervals for phones; the
duration head needs one integer frame count per eSpeak phoneme, in the exact
order of the eSpeak phoneme sequence. This module parses TextGrids (no praatio
dependency), normalizes stress marks, and matches the aligned phones to the
eSpeak sequence with a sequence aligner so insertions/deletions don't shift
everything after them.

Typical use::

    python data/textgrid_to_durations.py \
        --manifest out/v04/manifest.jsonl \
        --textgrids out/v04/mfa \
        --out out/v04/alignment.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from difflib import SequenceMatcher
from pathlib import Path

SILENCE = {"", "sp", "spn", "sil", "pau", "SIL", "PS", " ", "<eps>", "silence"}
STRESS_CHARS = "ˈˌ'"


def normalize_phone(phone: str) -> str:
    """Drop stress marks and surrounding whitespace for matching."""
    return "".join(ch for ch in phone.strip() if ch not in STRESS_CHARS)


# -- TextGrid parsing ------------------------------------------------------
_LONG_TIER = re.compile(
    r'class\s*=\s*"IntervalTier"\s*\n\s*name\s*=\s*"([^"]+)"(.*?)(?=\n\s*item\s*\[|\Z)',
    re.S,
)
_LONG_INTERVAL = re.compile(
    r"xmin\s*=\s*([0-9.eE+-]+)\s*\n\s*xmax\s*=\s*([0-9.eE+-]+)\s*\n\s*text\s*=\s*\"([^\"]*)\""
)
_SHORT_TIER = re.compile(r'"IntervalTier"\s*\n\s*"([^"]+)"\s*\n[0-9.eE+-]+\s+[0-9.eE+-]+\s*\n\s*(\d+)\s*\n')
_SHORT_INTERVAL = re.compile(r'([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+"([^"]*)"')


def parse_textgrid(text: str) -> dict[str, list[tuple[float, float, str]]]:
    """Return ``{tier_name: [(xmin, xmax, text), ...]}`` for interval tiers."""
    tiers: dict[str, list[tuple[float, float, str]]] = {}

    for m in _LONG_TIER.finditer(text):
        name, body = m.group(1), m.group(2)
        tiers[name] = [
            (float(a), float(b), c) for a, b, c in _LONG_INTERVAL.findall(body)
        ]

    if not tiers:
        pos = 0
        for m in _SHORT_TIER.finditer(text):
            name = m.group(1)
            # intervals follow the tier header until the declared count is read
            body = text[m.end() :]
            intervals = []
            consumed = 0
            for im in _SHORT_INTERVAL.finditer(body):
                intervals.append((float(im.group(1)), float(im.group(2)), im.group(3)))
                consumed = im.end()
                if len(intervals) >= int(m.group(2)):
                    break
            tiers[name] = intervals
            pos = m.end() + consumed
    return tiers


# -- Matching aligned phones to the eSpeak sequence ------------------------
def intervals_to_frames(
    intervals: list[tuple[float, float, str]], frame_rate: int = 80
) -> list[tuple[str, int]]:
    """Convert second-based intervals to ``(phone, frames)``, dropping silence."""
    out = []
    for start, end, phone in intervals:
        if phone.strip() in SILENCE:
            continue
        start_f = int(round(start * frame_rate))
        end_f = int(round(end * frame_rate))
        out.append((phone, max(0, end_f - start_f)))
    return out


def match_durations(
    espeak_phones: list[str], aligned: list[tuple[str, int]]
) -> list[int]:
    """Return one frame duration per eSpeak phoneme.

    ``aligned`` is the aligner output after ``intervals_to_frames``. Equal
    blocks pair one-to-one; replaced blocks split their frames evenly (the
    remainder goes to the last eSpeak phone); eSpeak phones with no aligned
    counterpart get 0 frames.
    """
    a = [normalize_phone(p) for p in espeak_phones]
    b = [normalize_phone(p) for p, _ in aligned]
    durs = [0] * len(a)
    matcher = SequenceMatcher(a=a, b=b, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                durs[i1 + k] = aligned[j1 + k][1]
        elif tag == "replace":
            n = i2 - i1
            total = sum(d for _, d in aligned[j1:j2])
            base, rem = divmod(total, n) if n else (0, 0)
            for k in range(n):
                durs[i1 + k] = base + (rem if k == n - 1 else 0)
        # 'delete' (eSpeak only) stays 0; 'insert' (aligner only) is ignored
    return durs


def textgrid_to_durations(
    textgrid_text: str,
    espeak_phones: list[str],
    phones_tier: str = "phones",
    frame_rate: int = 80,
) -> list[int]:
    tiers = parse_textgrid(textgrid_text)
    if phones_tier not in tiers:
        raise KeyError(f"tier {phones_tier!r} not in TextGrid (have {sorted(tiers)})")
    return match_durations(espeak_phones, intervals_to_frames(tiers[phones_tier], frame_rate))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--textgrids", required=True, help="directory of <id>.TextGrid files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--phones-tier", default="phones")
    ap.add_argument("--frame-rate", type=int, default=80)
    ap.add_argument("--id-key", default="id")
    ap.add_argument("--text-key", default="text")
    ap.add_argument("--lang-key", default="lang")
    ap.add_argument("--default-lang", default="en-us")
    args = ap.parse_args()

    from chotu_tts.cli.espeak_durations import phoneme_sequence

    tg_dir = Path(args.textgrids)
    rows = [
        json.loads(line)
        for line in Path(args.manifest).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    out = []
    for row in rows:
        uid = str(row[args.id_key])
        tg = tg_dir / f"{uid}.TextGrid"
        if not tg.exists() or args.text_key not in row:
            continue
        phones = phoneme_sequence(row[args.text_key], row.get(args.lang_key, args.default_lang))
        durs = textgrid_to_durations(
            tg.read_text(encoding="utf-8", errors="replace"), phones, args.phones_tier, args.frame_rate
        )
        out.append(
            {
                "id": uid,
                "phonemes": phones,
                "durs_frames": durs,
                "total_frames": int(sum(durs)),
            }
        )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in out) + ("\n" if out else ""),
        encoding="utf-8",
    )
    print(f"wrote {len(out)} aligned rows to {args.out}")


if __name__ == "__main__":
    main()
