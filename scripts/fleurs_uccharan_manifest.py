"""Build the intersection manifest between uccharan.LANGUAGES and google/fleurs.

Usage::

    uv run python scripts/fleurs_uccharan_manifest.py \
        --out data/fleurs_uccharan_manifest.json \
        --max-min-per-lang 30 --sample-rate 24000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import uccharan

# Verified against Hugging Face `google/fleurs` official 102 language configs.
# Regional variants without a distinct FLEURS config (en-gb, pt, fr-be, fr-ch,
# vi-vn-x-south) and languages absent from FLEURS are intentionally omitted.
UCCHARAN_TO_FLEURS: dict[str, str] = {
    "en-us": "en_us",
    "hi": "hi_in",
    "bn": "bn_in",
    "mr": "mr_in",
    "te": "te_in",
    "ne": "ne_np",
    "kn": "kn_in",
    "ta": "ta_in",
    "ml": "ml_in",
    "as": "as_in",
    "gu": "gu_in",
    "pa": "pa_in",
    "or": "or_in",
    "ur": "ur_pk",
    "sd": "sd_in",
    "fa": "fa_ir",
    "es": "es_419",
    "de": "de_de",
    "nl": "nl_nl",
    "fr": "fr_fr",
    "it": "it_it",
    "pt-br": "pt_br",
    "pl": "pl_pl",
    "tr": "tr_tr",
    "cs": "cs_cz",
    "sv": "sv_se",
    "ca": "ca_es",
    "ro": "ro_ro",
    "hu": "hu_hu",
    "fi": "fi_fi",
    "nb": "nb_no",
    "da": "da_dk",
    "el": "el_gr",
    "id": "id_id",
    "ms": "ms_my",
    "sw": "sw_ke",
    "ru": "ru_ru",
    "uk": "uk_ua",
    "ar": "ar_eg",
    "vi": "vi_vn",
    "ko": "ko_kr",
    "cmn": "cmn_hans_cn",
    "yue": "yue_hant_hk",
    "tl": "fil_ph",
    "he": "he_il",
    "th": "th_th",
    "ja": "ja_jp",
    "lv": "lv_lv",
    "sr": "sr_rs",
    "hr": "hr_hr",
    "bs": "bs_ba",
    "ka": "ka_ge",
    "lt": "lt_lt",
    "sk": "sk_sk",
    "kk": "kk_kz",
    "sl": "sl_si",
    "et": "et_ee",
    "cy": "cy_gb",
    "is": "is_is",
    "lb": "lb_lu",
}

MAPPING_NOTES: dict[str, str] = {
    "es": "FLEURS provides Latin American Spanish (es_419) only.",
    "ar": "FLEURS provides Egyptian Arabic (ar_eg) only.",
    "tl": "FLEURS uses Filipino (fil_ph), the standardized register of Tagalog.",
    "en-gb": "No en_gb config in FLEURS (only en_us, mapped to en-us).",
    "pt": "No pt_pt config in FLEURS (only pt_br, mapped to pt-br).",
    "fr-be": "No fr_be config in FLEURS (only fr_fr, mapped to fr).",
    "fr-ch": "No fr_ch config in FLEURS (only fr_fr, mapped to fr).",
    "vi-vn-x-south": "No South Vietnamese config in FLEURS (only vi_vn, mapped to vi).",
}


def estimate_storage(
    n_langs: int,
    max_min_per_lang: float = 30.0,
    sample_rate: int = 24000,
    bits_per_sample: int = 16,
) -> dict[str, float]:
    """Estimate mono uncompressed PCM WAV storage and total audio duration."""
    if n_langs < 0 or max_min_per_lang < 0 or sample_rate <= 0 or bits_per_sample <= 0:
        raise ValueError("n_langs/max_min_per_lang must be >= 0 and sample_rate/bits_per_sample > 0")
    total_minutes = n_langs * max_min_per_lang
    total_hours = total_minutes / 60.0
    bytes_per_sec = sample_rate * (bits_per_sample / 8.0)
    mb_per_lang = (max_min_per_lang * 60.0 * bytes_per_sec) / (1024.0 * 1024.0)
    total_gb = (total_minutes * 60.0 * bytes_per_sec) / (1024.0**3)
    return {
        "max_min_per_lang": max_min_per_lang,
        "sample_rate": sample_rate,
        "bits_per_sample": bits_per_sample,
        "total_minutes": round(total_minutes, 2),
        "total_hours": round(total_hours, 2),
        "mb_per_lang": round(mb_per_lang, 2),
        "total_gb": round(total_gb, 3),
    }


def build_manifest(
    max_min_per_lang: float = 30.0,
    sample_rate: int = 24000,
) -> dict[str, Any]:
    """Build the uccharan ∩ FLEURS manifest dynamically from uccharan.LANGUAGES."""
    languages = list(uccharan.LANGUAGES)
    supported: list[dict[str, str]] = []
    missing: list[str] = []

    for code in languages:
        cfg = UCCHARAN_TO_FLEURS.get(code)
        if cfg:
            supported.append({"uccharan_code": code, "fleurs_config": cfg})
        else:
            missing.append(code)

    notes = {code: note for code, note in MAPPING_NOTES.items() if code in languages}

    return {
        "dataset": "google/fleurs",
        "uccharan_count": len(languages),
        "supported_count": len(supported),
        "missing_count": len(missing),
        "supported": supported,
        "missing": missing,
        "notes": notes,
        "estimates": estimate_storage(
            n_langs=len(supported),
            max_min_per_lang=max_min_per_lang,
            sample_rate=sample_rate,
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build uccharan ∩ google/fleurs manifest.")
    ap.add_argument("--out", default="data/fleurs_uccharan_manifest.json")
    ap.add_argument("--max-min-per-lang", type=float, default=30.0)
    ap.add_argument("--sample-rate", type=int, default=24000)
    args = ap.parse_args()

    manifest = build_manifest(
        max_min_per_lang=args.max_min_per_lang,
        sample_rate=args.sample_rate,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    est = manifest["estimates"]
    print(f"wrote {out}")
    print(
        f"uccharan: {manifest['uccharan_count']} | "
        f"supported: {manifest['supported_count']} | "
        f"missing: {manifest['missing_count']}"
    )
    print(
        f"estimate @ {est['max_min_per_lang']:.1f} min/lang, {est['sample_rate']} Hz PCM16: "
        f"{est['total_hours']:.2f} h total | "
        f"{est['mb_per_lang']:.1f} MB/lang | "
        f"{est['total_gb']:.2f} GB total"
    )
    print(f"missing: {', '.join(manifest['missing'])}")


if __name__ == "__main__":
    main()
