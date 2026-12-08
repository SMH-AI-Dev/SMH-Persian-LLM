"""Extract Persian image-caption pairs from coco-flickr-fa into a manifest."""

import argparse
import glob
import hashlib
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from smh_persian_llm.normalize import normalize_chars, strip_diacritics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "datasets"
OUT = ROOT / "data" / "vlm"


def pick(d, keys):
    for k in keys:
        v = d.get(k)
        if v is not None:
            return v
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-images", type=int, default=9000)
    ap.add_argument("--max-captions-per-image", type=int, default=2)
    ap.add_argument("--out", default=str(OUT / "manifest.jsonl"))
    args = ap.parse_args()

    img_dir = OUT / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    pattern = str(DS / "coco_flickr_fa/**/*.parquet")
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"no parquet files under {pattern}")

    import pyarrow.parquet as pq

    rows_out, used = [], 0
    for path in files:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=32):
            for row in batch.to_pylist():
                if used >= args.max_images:
                    break
                img = pick(row, ["image", "img", "picture"])
                caps = pick(row, ["captions", "caption", "text", "sentence", "sentences", "alt_text"])
                if img is None or caps is None:
                    continue
                if isinstance(caps, dict):
                    caps = caps.get("bytes")
                if isinstance(caps, str):
                    caps = [caps]
                if not isinstance(caps, list) or not caps:
                    continue
                if isinstance(img, dict):
                    data = img.get("bytes")
                    if not data:
                        continue
                elif isinstance(img, (bytes, bytearray)):
                    data = bytes(img)
                else:
                    continue
                h = hashlib.md5(data).hexdigest()[:16]
                fname = f"{h}.jpg"
                fpath = img_dir / fname
                if not fpath.exists():
                    try:
                        from PIL import Image
                        im = Image.open(io.BytesIO(data)).convert("RGB")
                        if max(im.size) > 1024:
                            im.thumbnail((1024, 1024))
                        im.save(fpath, "JPEG", quality=90)
                    except Exception:
                        continue
                good = []
                for c in caps:
                    if not isinstance(c, str):
                        continue
                    t = " ".join(strip_diacritics(normalize_chars(c)).split())
                    if len(t) >= 5:
                        good.append(t)
                for t in good[:args.max_captions_per_image]:
                    rows_out.append({"image": f"images/{fname}", "text": t, "source": "coco-flickr-fa"})
                used += 1
                if used % 1000 == 0:
                    print(f"  {used} images, {len(rows_out)} pairs")
            if used >= args.max_images:
                break
        if used >= args.max_images:
            break

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows_out)} pairs from {used} images -> {args.out}")


if __name__ == "__main__":
    main()
