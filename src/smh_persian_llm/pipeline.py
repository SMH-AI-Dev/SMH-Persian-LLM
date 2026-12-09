"""Unified Persian multimodal assistant: text, speech, images and video."""

import json
import os
from pathlib import Path

from .asr import PersianASR, extract_audio
from .llm import LlamaServer, TransformersChat, default_messages
from .persona import CREATOR, MODEL_NAME, SYSTEM_PROMPT
from .tts import PersianTTS
from .vlm import PersianVLM


def bundle_root(model_dir: str | Path | None = None) -> Path:
    if model_dir:
        return Path(model_dir)
    env = os.environ.get("SMH_MODEL_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "models" / "SMH-Persian-LLM"


def _first(pattern: str, base: Path) -> Path | None:
    hits = sorted(base.glob(pattern)) if base.exists() else []
    return hits[0] if hits else None


class PersianAssistant:
    def __init__(self, model_dir: str | Path | None = None, want_asr: bool = True,
                 want_tts: bool = True, want_vision: bool = True):
        self.root = bundle_root(model_dir)
        self.want_asr, self.want_tts, self.want_vision = want_asr, want_tts, want_vision
        self.manifest = {}
        mpath = self.root / "manifest.json"
        if mpath.exists():
            self.manifest = json.loads(mpath.read_text(encoding="utf-8"))

        self._llm = None
        self._vlm = None
        self._asr = None
        self._tts = None

    # ---------- components (lazy) ----------
    @property
    def llm(self):
        if self._llm is None:
            gguf = _first("llm/*.gguf", self.root)
            if gguf:
                self._llm = LlamaServer(gguf, port=8081)
            else:
                merged = _first("llm/merged", self.root) or _first("llm", self.root)
                if merged is None or not (Path(merged) / "config.json").exists():
                    raise FileNotFoundError(f"No LLM found under {self.root / 'llm'}")
                self._llm = TransformersChat(merged)
        return self._llm

    @property
    def vlm(self):
        if self._vlm is None:
            vision_dir = self.root / "vision"
            ggups = sorted(vision_dir.glob("*.gguf")) if vision_dir.exists() else []
            model = next((p for p in ggups if "mmproj" not in p.name.lower()), None)
            if model is None:
                raise FileNotFoundError(f"No vision GGUF found under {vision_dir}")
            mmproj = next((p for p in ggups if "mmproj" in p.name.lower()), None)
            if mmproj is None:
                raise FileNotFoundError("No mmproj GGUF found for the vision model")
            self._vlm = PersianVLM(model, mmproj, port=8082)
        return self._vlm

    @property
    def asr(self):
        if self._asr is None:
            self._asr = PersianASR(self.root / "asr")
        return self._asr

    @property
    def tts(self):
        if self._tts is None:
            self._tts = PersianTTS(self.root / "tts")
        return self._tts

    # ---------- capabilities ----------
    def info(self) -> dict:
        return {
            "model": self.manifest.get("name", MODEL_NAME),
            "version": self.manifest.get("version", "1.0.0"),
            "creator": self.manifest.get("creator", CREATOR),
            "components": self.manifest.get("components", {}),
            "root": str(self.root),
        }

    def chat(self, text: str, history: list[dict] | None = None, temperature: float = 0.7,
             max_tokens: int = 768) -> str:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages += history or []
        messages.append({"role": "user", "content": text})
        if isinstance(self.llm, LlamaServer):
            self.llm.start()
        return self.llm.chat(messages, temperature=temperature, max_tokens=max_tokens)

    def transcribe(self, audio_path: str | Path) -> dict:
        return self.asr.transcribe(audio_path)

    def speak(self, text: str, out_path: str | Path | None = None) -> Path:
        return self.tts.synthesize(text, out_path)

    def voice_chat(self, audio_path: str | Path, out_wav: str | Path | None = None) -> dict:
        heard = self.transcribe(audio_path)
        reply = self.chat(heard["text"])
        wav = self.speak(reply, out_wav)
        return {"user_text": heard["text"], "reply": reply, "wav": str(wav)}

    def describe(self, media_path: str | Path, prompt: str | None = None,
                 max_frames: int = 8) -> str:
        path = Path(media_path)
        suffix = path.suffix.lower()
        vlm = self.vlm
        vlm.start()
        if suffix in {".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".m4v", ".ts"}:
            transcript = None
            if self.want_asr and vlm.video_has_audio(path):
                try:
                    wav = extract_audio(path)
                    transcript = self.transcribe(wav)["text"]
                except Exception:
                    transcript = None
            return vlm.describe_video(path, prompt=prompt, max_frames=max_frames, transcript=transcript)
        return vlm.describe_image(path, prompt=prompt)

    def close(self) -> None:
        for comp in (self._llm, self._vlm):
            if isinstance(comp, LlamaServer):
                comp.stop()
            elif isinstance(comp, PersianVLM):
                comp.stop()
        self._llm = self._vlm = None
