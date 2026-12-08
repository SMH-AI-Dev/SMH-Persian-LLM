"""Persian speech recognition with a fine-tuned Whisper-small (CTranslate2)."""

import os
import subprocess
import tempfile
from pathlib import Path


def _default_asr_dir() -> Path:
    root = os.environ.get("SMH_MODEL_DIR", str(Path(__file__).resolve().parents[2] / "models" / "SMH-Persian-LLM"))
    return Path(root) / "asr"


class PersianASR:
    def __init__(self, model_dir: str | Path | None = None, device: str = "cuda",
                 compute_type: str = "float16"):
        self.model_dir = Path(model_dir) if model_dir else _default_asr_dir()
        self.device = device
        self.compute_type = compute_type
        self._model = None

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel
            try:
                self._model = WhisperModel(str(self.model_dir), device=self.device,
                                           compute_type=self.compute_type)
            except Exception:
                self._model = WhisperModel(str(self.model_dir), device="cpu", compute_type="int8")
        return self._model

    def transcribe(self, audio_path: str | Path, beam_size: int = 5) -> dict:
        model = self._load()
        segments, info = model.transcribe(
            str(audio_path), language="fa", beam_size=beam_size,
            vad_filter=True, vad_parameters={"min_silence_duration_ms": 400},
        )
        segs = [{"start": s.start, "end": s.end, "text": s.text.strip()} for s in segments]
        text = " ".join(s["text"] for s in segs).strip()
        return {"text": text, "segments": segs, "language": info.language,
                "language_probability": float(info.language_probability)}


def extract_audio(video_path: str | Path, out_wav: str | Path | None = None) -> Path:
    """Extract a 16 kHz mono wav track from any media file using the bundled ffmpeg."""
    root = Path(__file__).resolve().parents[2]
    ffmpeg = None
    for cand in root.glob("tools/ffmpeg-master-latest-win64-gpl/bin/ffmpeg.exe"):
        ffmpeg = str(cand)
        break
    ffmpeg = ffmpeg or os.environ.get("FFMPEG_BIN", "ffmpeg")

    if out_wav is None:
        fd, out_wav = tempfile.mkstemp(suffix=".wav", prefix="smh_audio_")
        os.close(fd)
    cmd = [ffmpeg, "-y", "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000",
           "-f", "wav", str(out_wav)]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not Path(out_wav).exists() or Path(out_wav).stat().st_size < 1000:
        raise RuntimeError(f"ffmpeg audio extraction failed: {proc.stderr.decode('utf-8', 'ignore')[-500:]}")
    return Path(out_wav)
