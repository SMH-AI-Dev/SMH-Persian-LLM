"""Decode Persian speech datasets into 16 kHz wavs and a manifest."""

import argparse
import glob
import io
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from smh_persian_llm.normalize import normalize_chars, strip_diacritics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "datasets"
OUT = ROOT / "data" / "asr"

TEXT_KEYS = ["sentence", "transcription", "text", "normalized_text", "raw_transcription", "transcript"]


def read_wav_bytes(b: bytes):
    import soundfile as sf
    data, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data, sr


def resample(data, sr):
    if sr == 16000:
        return data
    import soxr
    return soxr.resample(np.asarray(data, dtype=np.float32), sr, 16000).astype(np.float32)


def extract(row):
    """Return (np.float32 mono, sr) from a parquet row dict."""
    for key in ("audio", "audio_bytes", "wav", "speech"):
        val = row.get(key)
        if isinstance(val, dict):
            if val.get("bytes"):
                return read_wav_bytes(val["bytes"])
            if val.get("path") and Path(val["path"]).exists():
                import soundfile as sf
                data, sr = sf.read(val["path"], dtype="float32")
                return data, sr
        elif isinstance(val, (bytes, bytearray)):
            return read_wav_bytes(bytes(val))
    if "array" in row and isinstance(row["array"], (list, np.ndarray)):
        sr = row.get("sampling_rate") or row.get("sample_rate") or 16000
        return np.asarray(row["array"], dtype=np.float32), int(sr)
    return None, None


def text_of(row):
    for key in TEXT_KEYS:
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            txt = strip_diacritics(normalize_chars(val))
            txt = " ".join(txt.split())
            if len(txt) >= 2:
                return txt
    return None


def parquet_rows(pattern):
    import pyarrow.parquet as pq
    for path in sorted(glob.glob(pattern)):
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=64):
            yield from batch.to_pylist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv-hours", type=float, default=10)
    ap.add_argument("--mana-hours", type=float, default=6)
    ap.add_argument("--fleurs-hours", type=float, default=5)
    ap.add_argument("--youtube-hours", type=float, default=4)
    args = ap.parse_args()

    wav_dir = OUT / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "manifest.jsonl"

    import soundfile as sf

    sources = {
        "cv": (str(DS / "cv17_fa/**/*.parquet"), args.cv_hours),
        "mana": (str(DS / "mana_tts/**/*.parquet"), args.mana_hours),
        "fleurs": (str(DS / "fleurs_fa/**/*.parquet"), args.fleurs_hours),
        "youtube": (str(DS / "youtube_asr_fa/**/*.parquet"), args.youtube_hours),
    }

    random.seed(0)
    totals = {}
    with open(manifest_path, "w", encoding="utf-8") as out:
        for source, (pattern, max_hours) in sources.items():
            budget = max_hours * 3600.0
            used = 0.0
            count = 0
            files = sorted(glob.glob(pattern))
            if not files:
                print(f"[{source}] no files (pattern={pattern})")
                continue
            print(f"[{source}] {len(files)} shard(s), budget {max_hours}h")
            for row in parquet_rows(pattern):
                if used >= budget:
                    break
                try:
                    data, sr = extract(row)
                except Exception:
                    continue
                text = text_of(row)
                if data is None or text is None:
                    continue
                data = resample(data, sr)
                dur = len(data) / 16000.0
                if dur < 0.4 or dur > 32.0:
                    continue
                name = f"{source}_{count:06d}.wav"
                sf.write(wav_dir / name, data, 16000, subtype="PCM_16")
                out.write(json.dumps({"audio": f"wavs/{name}", "text": text,
                                      "source": source, "duration": round(dur, 2)},
                                     ensure_ascii=False) + "\n")
                used += dur
                count += 1
                if count % 500 == 0:
                    print(f"  [{source}] {count} clips, {used/3600:.2f}h")
            totals[source] = (count, used / 3600)
            print(f"[{source}] done: {count} clips, {used/3600:.2f}h")

    print("\n=== totals ===")
    total_h = 0
    for s, (c, h) in totals.items():
        print(f"  {s:8s} {c:6d} clips  {h:5.2f} h")
        total_h += h
    print(f"  TOTAL    {total_h:5.2f} h -> {manifest_path}")


if __name__ == "__main__":
    main()
