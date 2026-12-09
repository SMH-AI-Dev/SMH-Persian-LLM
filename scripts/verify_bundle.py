"""End-to-end verification of the assembled SMH-Persian-LLM bundle."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smh_persian_llm.pipeline import PersianAssistant  # noqa: E402


def ffmpeg() -> str:
    hits = list((ROOT / "tools").glob("ffmpeg-master-latest-win64-gpl/bin/ffmpeg.exe"))
    return str(hits[0]) if hits else "ffmpeg"


def pick_image() -> Path | None:
    manifest = ROOT / "data" / "vlm" / "manifest.jsonl"
    if manifest.exists():
        first = json.loads(open(manifest, encoding="utf-8").readline())
        p = manifest.parent / first["image"]
        if p.exists():
            return p
    from PIL import Image, ImageDraw
    out = Path(tempfile.mkstemp(suffix=".jpg", prefix="smh_test_image_")[1])
    img = Image.new("RGB", (640, 480), (235, 240, 245))
    d = ImageDraw.Draw(img)
    d.rectangle([80, 120, 560, 360], fill=(60, 120, 200))
    d.ellipse([260, 180, 380, 300], fill=(250, 220, 60))
    d.text((240, 60), "SMH Persian LLM test image", fill=(0, 0, 0))
    img.save(out, "JPEG")
    return out


def make_test_video() -> Path | None:
    img = pick_image()
    if img is None:
        return None
    out = Path(tempfile.mkstemp(suffix=".mp4", prefix="smh_test_video_")[1])
    cmd = [ffmpeg(), "-y", "-loop", "1", "-i", str(img), "-f", "lavfi", "-i",
           "sine=frequency=440:duration=3", "-shortest", "-t", "3",
           "-vf", "scale=640:-2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(out)]
    proc = subprocess.run(cmd, capture_output=True)
    return out if proc.returncode == 0 and out.exists() else None


def main():
    print("manifest:", (ROOT / "models/SMH-Persian-LLM/manifest.json").exists())
    a = PersianAssistant(want_asr=True, want_tts=True, want_vision=True)
    print(json.dumps(a.info(), ensure_ascii=False, indent=2)[:1200])

    print("\n=== chat ===")
    print(a.chat("سلام! خودت را معرفی کن.")[:500])

    print("\n=== tts ===")
    wav = a.speak("سلام، این یک آزمایش تلفظ فارسی است. امروز ۱۴۰۳/۰۵/۱۲ است.")
    print("wav:", wav, Path(wav).stat().st_size, "bytes")

    print("\n=== asr (round-trip on tts wav) ===")
    print(a.transcribe(wav)["text"])

    img = pick_image()
    if img:
        print("\n=== vision (image) ===")
        print(a.describe(img)[:600])
    vid = make_test_video()
    if vid:
        print("\n=== vision (video) ===")
        print(a.describe(vid, max_frames=4)[:600])
    a.close()


if __name__ == "__main__":
    main()
