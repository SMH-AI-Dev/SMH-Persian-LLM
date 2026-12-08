"""Persian vision/video understanding through the SmolVLM GGUF running in llama.cpp."""

import base64
import mimetypes
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from .llm import LlamaServer
from .persona import SYSTEM_PROMPT

IMAGE_PROMPT = "این تصویر را دقیق و به زبان فارسی توصیف کن. اگر متن یا جزئیات مهمی دارد، آن‌ها را هم بگو."
VIDEO_PROMPT = ("این فریم‌ها از یک ویدیو هستند. اتفاق‌های اصلی، اشخاص، مکان و روند ویدیو را "
                "به زبان فارسی توصیف کن. اگر گفتار یا زیرنویس مهمی وجود دارد، به آن اشاره کن.")


def _ffmpeg_tool(name: str) -> str:
    root = Path(__file__).resolve().parents[2]
    hits = list(root.glob(f"tools/ffmpeg-master-latest-win64-gpl/bin/{name}.exe"))
    if hits:
        return str(hits[0])
    found = shutil.which(name)
    return found or name


def _data_url(path: str | Path) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    mime = mime or "image/jpeg"
    b64 = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


class PersianVLM:
    def __init__(self, model_path: str | Path, mmproj_path: str | Path, port: int = 8082,
                 ctx: int = 4096, server_bin: str | Path | None = None):
        self.server = LlamaServer(model_path, mmproj_path=mmproj_path, port=port,
                                  ngl=99, ctx=ctx, server_bin=server_bin,
                                  log_path="logs/llama_vlm_server.log")

    def start(self):
        self.server.start()
        return self

    def stop(self):
        self.server.stop()

    def describe_image(self, image_path: str | Path, prompt: str | None = None,
                       temperature: float = 0.4, max_tokens: int = 512) -> str:
        content = [
            {"type": "text", "text": prompt or IMAGE_PROMPT},
            {"type": "image_url", "image_url": {"url": _data_url(image_path)}},
        ]
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": content}]
        return self.server.chat(messages, temperature=temperature, max_tokens=max_tokens)

    def describe_video(self, video_path: str | Path, prompt: str | None = None, max_frames: int = 8,
                       transcript: str | None = None, temperature: float = 0.4,
                       max_tokens: int = 640) -> str:
        frames = self._sample_frames(video_path, max_frames=max_frames)
        text = prompt or VIDEO_PROMPT
        if transcript:
            text += f"\n\nگفتار استخراج‌شده از ویدیو: {transcript[:4000]}"
        content = [{"type": "text", "text": text}]
        for f in frames:
            content.append({"type": "image_url", "image_url": {"url": _data_url(f)}})
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": content}]
        try:
            return self.server.chat(messages, temperature=temperature, max_tokens=max_tokens)
        finally:
            shutil.rmtree(Path(frames[0]).parent, ignore_errors=True)

    def video_has_audio(self, video_path: str | Path) -> bool:
        ffprobe = _ffmpeg_tool("ffprobe")
        cmd = [ffprobe, "-v", "error", "-select_streams", "a", "-show_entries",
               "stream=codec_type", "-of", "csv=p=0", str(video_path)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        return "audio" in (proc.stdout or "")

    @staticmethod
    def _sample_frames(video_path: str | Path, max_frames: int = 8) -> list[Path]:
        ffprobe = _ffmpeg_tool("ffprobe")
        ffmpeg = _ffmpeg_tool("ffmpeg")
        probe = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video_path)],
            capture_output=True, text=True)
        try:
            duration = float(probe.stdout.strip().splitlines()[0])
        except (ValueError, IndexError):
            duration = float(max_frames)
        fps = max(min(max_frames / max(duration, 1e-3), 2.0), 0.05)
        outdir = Path(tempfile.mkdtemp(prefix="smh_frames_"))
        pattern = str(outdir / "frame_%03d.jpg")
        subprocess.run(
            [ffmpeg, "-y", "-i", str(video_path), "-vf", f"fps={fps:.4f},scale=512:-2",
             "-frames:v", str(max_frames), pattern],
            capture_output=True)
        frames = sorted(outdir.glob("frame_*.jpg"))[:max_frames]
        if not frames:
            raise RuntimeError("No frames could be extracted from the video.")
        return frames
