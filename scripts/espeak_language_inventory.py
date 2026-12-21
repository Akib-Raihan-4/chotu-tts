"""Inventory eSpeak NG languages and the phonemes each one needs.

Counts *languages*, not accents: voices sharing a base language code (en-US,
en-GB, en-rp, ...) are grouped under ``en`` and their phoneme tables unioned.

Requires an eSpeak NG source checkout for ``phsource/`` (the installed
espeak-ng-data only has compiled tables). Usage::

    python scripts/espeak_language_inventory.py --espeak-src /path/to/espeak-ng
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path

# Kirschenbaum -> IPA table from espeak-ng src/libespeak-ng/dictionary.c
IPA1 = [
    0x20, 0x21, 0x22, 0x2B0, 0x24, 0x25, 0x0E6, 0x2C8, 0x28, 0x29, 0x27E, 0x2B, 0x2CC, 0x2D, 0x2E, 0x2F,
    0x252, 0x31, 0x32, 0x25C, 0x34, 0x35, 0x36, 0x37, 0x275, 0x39, 0x2D0, 0x2B2, 0x3C, 0x3D, 0x3E, 0x294,
    0x259, 0x251, 0x3B2, 0xE7, 0xF0, 0x25B, 0x46, 0x262, 0x127, 0x26A, 0x25F, 0x4B, 0x26B, 0x271, 0x14B, 0x254,
    0x3A6, 0x263, 0x280, 0x283, 0x3B8, 0x28A, 0x28C, 0x153, 0x3C7, 0xF8, 0x292, 0x32A, 0x5C, 0x5D, 0x5E, 0x5F,
    0x60, 0x61, 0x62, 0x63, 0x64, 0x65, 0x66, 0x261, 0x68, 0x69, 0x6A, 0x6B, 0x6C, 0x6D, 0x6E, 0x6F,
    0x70, 0x71, 0x72, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x7B, 0x7C, 0x7D, 0x303, 0x7F,
]

PHONEME_RE = re.compile(r"phoneme\s+(\S+)")
IPA_RE = re.compile(r"ipa\s+(.*)")
TABLE_RE = re.compile(r"phonemetable\s+(\S+)(?:\s+(\S+))?")
INCLUDE_RE = re.compile(r"include\s+(\S+)")


def mnemonic_to_ipa(name: str) -> str:
    out, first = [], True
    for ch in name:
        if ch == "/":
            break
        if first and ch == "_":
            break
        if not first and ch.isdigit():
            continue
        c = ord(ch)
        if 0x20 <= c < 0x80:
            c = IPA1[c - 0x20]
        out.append(chr(c))
        first = False
    return "".join(out)


def parse_ipa_value(value: str) -> str:
    value = value.strip()
    if not value or value == "NULL":
        return ""
    value = re.split(r"\s*//", value)[0].strip()
    value = re.sub(r"U\+([0-9A-Fa-f]{4,6})", lambda m: chr(int(m.group(1), 16)), value)
    return value.replace("|", "")  # '|' only suppresses tie bars, never printed


def parse_source(phsource: Path):
    """Return (file_phonemes, phoneme_ipa, tables).

    tables maps phoneme-table name -> set of phoneme names, resolved
    sequentially exactly like the eSpeak NG compiler (parent snapshot at
    declaration time, then includes/definitions are applied in order).
    """
    file_phonemes: dict[str, list[str]] = {}
    phoneme_ipa: dict[str, set[str]] = defaultdict(set)
    tables: dict[str, set[str]] = {}

    for path in sorted(phsource.glob("ph_*")) + [phsource / "phonemes"]:
        names: list[str] = []
        cur = None
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if not s or s.startswith("//"):
                continue
            m = PHONEME_RE.match(s)
            if m and cur is None:
                cur = m.group(1)
                names.append(cur)
                continue
            if cur is None:
                continue
            if s.startswith("endphoneme"):
                cur = None
            else:
                m = IPA_RE.match(s)
                if m:
                    ipa = parse_ipa_value(m.group(1))
                    if ipa:
                        phoneme_ipa[cur].add(ipa)
        file_phonemes[path.name] = names

    tables["base"] = set()
    current = "base"
    in_phonemes_file = False
    for line in (phsource / "phonemes").read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith("//"):
            continue
        m = TABLE_RE.match(s)
        if m:
            in_phonemes_file = True
            name, parent = m.group(1), m.group(2)
            tables[name] = set(tables.get(parent, set())) if parent else set()
            current = name
            continue
        m = INCLUDE_RE.match(s)
        if m and in_phonemes_file:
            tables[current] |= set(file_phonemes.get(m.group(1), []))
            continue
        m = PHONEME_RE.match(s)
        if m:
            tables[current].add(m.group(1))

    return file_phonemes, phoneme_ipa, tables


def ipa_chars(phonemes, phoneme_ipa):
    chars = set()
    for name in phonemes:
        vals = phoneme_ipa.get(name)
        if vals:
            for v in vals:
                chars.update(v)
        chars.update(mnemonic_to_ipa(name))
    return chars


def parse_lang_files(data_dir: Path):
    """base language code -> {'name': [...], 'tables': set(), 'voices': [...]}"""
    langs: dict[str, dict] = defaultdict(lambda: {"names": set(), "tables": [], "voices": []})
    for path in data_dir.rglob("*"):
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        codes = re.findall(r"^language\s+(\S+)", text, re.M)
        if not codes:
            continue
        base = codes[0].split("-")[0]
        entry = langs[base]
        nm = re.search(r"^name\s+(.+)$", text, re.M)
        entry["names"].add(nm.group(1).strip() if nm else codes[0])
        entry["voices"].append(codes[0])
        directives = re.findall(r"^phonemes\s+(\S+)", text, re.M)
        entry["tables"].append(directives[-1] if directives else base)
    return langs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--espeak-src", default=os.environ.get("ESPEAK_NG_SRC", ""))
    ap.add_argument("--out", default="data/espeak_language_inventory.json")
    args = ap.parse_args()
    if not args.espeak_src:
        raise SystemExit("Provide --espeak-src (or set ESPEAK_NG_SRC) to an espeak-ng checkout.")
    src = Path(args.espeak_src)
    phsource = src / "phsource"

    import espeakng_loader  # only for the lang/ data directory

    data_dir = Path(str(espeakng_loader.get_data_path())) / "lang"

    _, phoneme_ipa, tables = parse_source(phsource)
    langs = parse_lang_files(data_dir)

    resolved = {}
    for code, info in langs.items():
        needed = set()
        used_tables = set()
        for t in info["tables"]:
            if t in tables:
                needed |= tables[t]
                used_tables.add(t)
            elif code in tables:
                needed |= tables[code]
                used_tables.add(code)
        resolved[code] = {
            "names": sorted(info["names"]),
            "voices": sorted(info["voices"]),
            "tables": sorted(used_tables),
            "phonemes": needed,
        }

    all_phonemes = set().union(*(r["phonemes"] for r in resolved.values())) if resolved else set()
    base1 = tables.get("base1", set())

    rows = []
    for code in sorted(resolved):
        r = resolved[code]
        others = set().union(*(resolved[c]["phonemes"] for c in resolved if c != code)) if len(resolved) > 1 else set()
        rows.append(
            {
                "language": code,
                "names": r["names"],
                "voices": r["voices"],
                "tables": r["tables"],
                "phonemes": len(r["phonemes"]),
                "ipa_chars": len(ipa_chars(r["phonemes"], phoneme_ipa)),
                "extra_vs_base1": len(r["phonemes"] - base1),
                "unique_to_language": sorted(r["phonemes"] - others),
            }
        )

    summary = {
        "languages": len(resolved),
        "voices_or_accents": sum(len(r["voices"]) for r in resolved.values()),
        "phoneme_tables_in_source": len(tables),
        "union_phonemes": len(all_phonemes),
        "union_ipa_chars": len(ipa_chars(all_phonemes, phoneme_ipa)),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "languages": rows}, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print()
    print(f"{'lang':6} {'phn':>4} {'ipa':>4} {'+base1':>6} {'uniq':>4}  tables")
    for row in rows:
        print(
            f"{row['language']:6} {row['phonemes']:4} {row['ipa_chars']:4} "
            f"{row['extra_vs_base1']:6} {len(row['unique_to_language']):4}  {','.join(row['tables'])}"
        )
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
