"""Generate a validation set (audio + duration-head targets) from the v0.3 model.

For each sentence: misaki G2P -> v0.3 phoneme ids -> encoder -> duration head
(frames) -> frame expansion -> decoder -> vocoder. Saves 24 kHz WAVs and a
manifest with the predicted durations, so v0.4 can be validated against a
known-good teacher.

CPU-only friendly::

    OMP_NUM_THREADS=8 python scripts/make_v03_val_set.py \
        --texts data/text.example.csv --n 50 --voice af_heart \
        --out-dir .local/val50 --device cpu --threads 8
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import wave
from pathlib import Path

import numpy as np
import torch

from chotu_tts.cli.hub import get_pt_model_path, get_vocab_path, get_voice_path
from chotu_tts.cli.models import ChotuV03Predictor, ChotuV03Vocoder
from chotu_tts.cli.textnorm import text_to_phoneme_ids
from chotu_tts.cli.voices import load_voice


def read_texts(path: Path, n: int, seed: int, min_chars: int, max_chars: int) -> list[str]:
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            rows = [row["text"] for row in reader if row.get("text")]
    else:
        rows = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [" ".join(r.split()) for r in rows]
    rows = [r for r in rows if min_chars <= len(r) <= max_chars]
    random.Random(seed).shuffle(rows)
    return rows[:n]


def write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", default="data/text.example.csv")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--voice", default="af_heart")
    ap.add_argument("--out-dir", default=".local/val50")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--min-chars", type=int, default=20)
    ap.add_argument("--max-chars", type=int, default=300)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)

    ckpt = torch.load(get_pt_model_path(), map_location="cpu", weights_only=False)
    predictor = ChotuV03Predictor(ckpt["predictor_config"]).to(device).eval()
    vocoder = ChotuV03Vocoder(ckpt["vocoder_config"]).to(device).eval()
    predictor.load_state_dict(ckpt["pred_state_dict"], strict=True)
    vocoder.load_state_dict(ckpt["vocoder_state_dict"], strict=True)

    vocab_path = get_vocab_path()
    voice_vec = torch.from_numpy(load_voice(get_voice_path(args.voice), dim=predictor.voice_dim)).to(
        device, dtype=torch.float32
    )
    enc_dim = predictor.enc_dim
    enc_spk = voice_vec[:, :enc_dim]
    dec_spk = voice_vec[:, enc_dim:]

    texts = read_texts(Path(args.texts), args.n, args.seed, args.min_chars, args.max_chars)
    if not texts:
        raise SystemExit("no texts selected")

    out_dir = Path(args.out_dir)
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    sample_rate = vocoder.hop_out * 80  # 300 * 80 = 24000

    manifest = []
    with torch.inference_mode():
        for i, text in enumerate(texts):
            ids = text_to_phoneme_ids(text, vocab_path, args.voice)
            ids_t = torch.tensor([ids], dtype=torch.long, device=device)
            enc, log_dur = predictor.encode_phonemes_voice(ids_t, enc_spk, p_mask=None)
            durs = torch.clamp(
                torch.round(torch.exp(torch.clamp(log_dur[0], 0.0, 4.5))), min=1.0
            ).long()
            exp_enc, pos_feats = predictor.build_expansion_single(enc, durs)
            lf0, voi, mcep, bap, lat, energy = predictor.decode_frames_voice(
                exp_enc, pos_feats, dec_spk, f_mask=None
            )
            wav = vocoder(lf0, voi, mcep, bap, lat, energy, dec_spk)
            audio = wav.squeeze(0).detach().cpu().numpy().astype(np.float32)

            audio_frames = int(audio.size // vocoder.hop_out)
            total_frames = int(durs.sum())
            if abs(total_frames - audio_frames) > 1:
                raise RuntimeError(
                    f"{i}: duration head {total_frames} frames but audio has {audio_frames}"
                )

            uid = f"val_{i:04d}"
            wav_path = wav_dir / f"{uid}.wav"
            write_wav(wav_path, audio, sample_rate)
            manifest.append(
                {
                    "id": uid,
                    "text": text,
                    "voice": args.voice,
                    "ids": ids,
                    "durs_frames": [int(d) for d in durs],
                    "total_frames": total_frames,
                    "audio_frames": audio_frames,
                    "dur_s": round(audio.size / sample_rate, 3),
                    "wav": str(wav_path),
                }
            )
            print(f"{uid} {audio.size / sample_rate:5.2f}s {total_frames:4d} frames  {len(ids):3d} ids")

    (out_dir / "manifest.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in manifest) + "\n", encoding="utf-8"
    )
    with (out_dir / "texts.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "text"])
        for r in manifest:
            writer.writerow([r["id"], r["text"]])
    total_s = sum(r["dur_s"] for r in manifest)
    print(f"wrote {len(manifest)} clips ({total_s:.1f}s) to {out_dir}")


if __name__ == "__main__":
    main()
