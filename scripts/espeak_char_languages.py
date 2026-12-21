"""For every eSpeak NG IPA character, list the languages that can produce it."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from espeak_language_inventory import ipa_chars, parse_lang_files, parse_source  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--espeak-src", default=os.environ.get("ESPEAK_NG_SRC", ""))
    ap.add_argument("--out-json", default="data/espeak_char_languages.json")
    ap.add_argument("--out-md", default="data/espeak_char_languages.md")
    args = ap.parse_args()
    if not args.espeak_src:
        raise SystemExit("Provide --espeak-src (or set ESPEAK_NG_SRC).")

    import espeakng_loader

    phsource = Path(args.espeak_src) / "phsource"
    data_dir = Path(str(espeakng_loader.get_data_path())) / "lang"

    _, phoneme_ipa, tables = parse_source(phsource)
    langs = parse_lang_files(data_dir)

    char_langs: dict[str, set[str]] = defaultdict(set)
    for code, info in langs.items():
        needed = set()
        for t in info["tables"]:
            if t in tables:
                needed |= tables[t]
            elif code in tables:
                needed |= tables[code]
        for ch in ipa_chars(needed, phoneme_ipa):
            char_langs[ch].add(code)

    mapping = {ch: sorted(codes) for ch, codes in sorted(char_langs.items())}

    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [f"# eSpeak NG IPA characters and their languages ({len(mapping)} chars)", ""]
    for ch, codes in mapping.items():
        shown = ch if ch.isprintable() and ch != " " else "space"
        md.append(f"- `{shown}` (U+{ord(ch):04X}, {len(codes)}): {', '.join(codes)}")
    Path(args.out_md).write_text("\n".join(md) + "\n", encoding="utf-8")

    counts = sorted((len(v) for v in mapping.values()), reverse=True)
    print(f"chars: {len(mapping)}  languages: {len(langs)}")
    print(f"chars by language count: max={counts[0]} median={counts[len(counts)//2]} min={counts[-1]}")
    print(f"wrote {args.out_json} and {args.out_md}")


if __name__ == "__main__":
    main()
