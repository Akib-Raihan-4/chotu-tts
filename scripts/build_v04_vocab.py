"""Build the v0.4 phoneme vocabulary from an eSpeak NG source checkout.

Reuses the parsing helpers from ``espeak_language_inventory.py``: the
phoneme tables are resolved per language exactly as in the inventory, the
union of their IPA characters is taken, and stress marks plus the space
token are added.

Usage::

    python scripts/build_v04_vocab.py --espeak-src /path/to/espeak-ng
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from espeak_language_inventory import ipa_chars, parse_lang_files, parse_source  # noqa: E402

SPECIAL_TOKENS = ["BOS", "EOS", "PAD"]
# Passed as separate model features in v0.4, so they are not phoneme tokens.
PROSODY_FEATURE_CHARS = set("\u02c8\u02cc\u02e5\u02e6\u02e7\u02e8\u02e9")  # ˈ ˌ ˥ ˦ ˧ ˨ ˩
# Extra IPA notation seen in uccharan's improved espeak-ipa output (not in
# eSpeak's own language-reachable set).
EXTRA_IPA_CHARS = set("ɓɦʷˀ̍̚")
STRESS_MARKS = ["\u02c8", "\u02cc"]  # primary ˈ and secondary ˌ
SPACE = " "


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--espeak-src",
        default=os.environ.get("ESPEAK_NG_SRC", str(Path(tempfile.gettempdir()) / "espeak-ng-src")),
    )
    ap.add_argument("--data-dir", default=None, help="espeak-ng-data/lang (default: espeakng_loader)")
    ap.add_argument("--out", default="data/vocab_v04.json")
    ap.add_argument("--target-size", type=int, default=192)
    ap.add_argument(
        "--keep-prosody-chars",
        action="store_true",
        help="keep stress/tone marks as tokens even though v0.4 feeds them as features",
    )
    args = ap.parse_args()

    src = Path(args.espeak_src)
    phsource = src / "phsource"

    if args.data_dir:
        data_dir = Path(args.data_dir)
    else:
        import espeakng_loader  # only for the lang/ data directory

        data_dir = Path(str(espeakng_loader.get_data_path())) / "lang"

    _, phoneme_ipa, tables = parse_source(phsource)
    langs = parse_lang_files(data_dir)

    all_phonemes: set[str] = set()
    for code, info in langs.items():
        for t in info["tables"]:
            if t in tables:
                all_phonemes |= tables[t]
            elif code in tables:
                all_phonemes |= tables[code]

    base_chars = ipa_chars(all_phonemes, phoneme_ipa)
    chars = base_chars | set(STRESS_MARKS) | {SPACE} | EXTRA_IPA_CHARS
    if not args.keep_prosody_chars:
        chars -= PROSODY_FEATURE_CHARS

    n_reserved = max(0, args.target_size - len(SPECIAL_TOKENS) - len(chars))
    tokens = SPECIAL_TOKENS + [f"reserved_{i}" for i in range(1, n_reserved + 1)]

    vocab: dict[str, int] = {}
    for token in tokens:
        vocab[token] = len(vocab)
    for ch in sorted(chars):
        vocab[ch] = len(vocab)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ordered = {token: i for i, token in enumerate(sorted(vocab, key=vocab.get))}
    assert list(ordered.values()) == list(range(len(ordered)))
    out.write_text(json.dumps(ordered, ensure_ascii=False, indent=2), encoding="utf-8")

    ids = list(ordered.values())
    unique = len(set(ids)) == len(ids)
    contiguous = ids == list(range(len(ids)))

    print(f"base phoneme-set size: {len(base_chars)}")
    print(f"phoneme/space tokens:  {len(chars)}")
    print(f"reserved tokens:       {n_reserved}")
    print(f"total token count:     {len(ordered)}")
    print(f"ids unique:            {unique}")
    print(f"ids contiguous from 0: {contiguous}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
