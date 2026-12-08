"""Persian text-to-speech with Piper (correct pronunciation via espeak-ng phonemes)."""

import os
import subprocess
import tempfile
import wave
from pathlib import Path

from .normalize import normalize_for_tts


def _default_voice_dir() -> Path:
    root = os.environ.get("SMH_MODEL_DIR", str(Path(__file__).resolve().parents[2] / "models" / "SMH-Persian-LLM"))
    return Path(root) / "tts"


class PersianTTS:
    """Synthesize Persian speech.

    Uses piper-tts Python package when available, otherwise the Piper CLI binary.
    """

    def __init__(self, voice_dir: str | Path | None = None, voice: str = "fa_IR-amir-medium",
                 piper_bin: str | Path | None = None, length_scale: float = 1.0):
        self.voice_dir = Path(voice_dir) if voice_dir else _default_voice_dir()
        self.voice = voice
        self.model_path = self._find(f"{voice}.onnx")
        self.config_path = self._find(f"{voice}.onnx.json")
        self.piper_bin = str(piper_bin) if piper_bin else self._find_piper()
        self.length_scale = length_scale
        self._voice_obj = None

    def _find(self, name: str) -> Path:
        hits = list(self.voice_dir.rglob(name)) if self.voice_dir.exists() else []
        if not hits:
            raise FileNotFoundError(f"Piper voice file not found: {name} under {self.voice_dir}")
        return hits[0]

    def _find_piper(self) -> str | None:
        root = Path(__file__).resolve().parents[2]
        candidates = [
            root / "tools" / "piper" / "piper.exe",
            root / "tools" / "piper_windows_amd64" / "piper.exe",
        ]
        for c in candidates:
            if c.exists():
                return str(c)
        env = os.environ.get("PIPER_BIN")
        return env

    def available(self) -> bool:
        if self.model_path and self.config_path:
            if self._voice_obj is not None or self.piper_bin:
                return True
            try:
                import piper  # noqa: F401
                return True
            except ImportError:
                return False
        return False

    def _load_python_voice(self):
        if self._voice_obj is None:
            from piper.voice import PiperVoice  # type: ignore
            self._voice_obj = PiperVoice.load(str(self.model_path), config_path=str(self.config_path))
        return self._voice_obj

    def synthesize(self, text: str, out_path: str | Path | None = None) -> Path:
        spoken = normalize_for_tts(text)
        if out_path is None:
            fd, out_path = tempfile.mkstemp(suffix=".wav", prefix="smh_tts_")
            os.close(fd)
        out_path = Path(out_path)

        if self.piper_bin:
            cmd = [self.piper_bin, "--model", str(self.model_path), "--config", str(self.config_path),
                   "--output_file", str(out_path)]
            if self.length_scale != 1.0:
                cmd += ["--length_scale", str(self.length_scale)]
            proc = subprocess.run(cmd, input=spoken.encode("utf-8"), capture_output=True)
            if proc.returncode != 0:
                raise RuntimeError(f"Piper failed: {proc.stderr.decode('utf-8', 'ignore')[:500]}")
            return out_path

        voice = self._load_python_voice()
        with wave.open(str(out_path), "wb") as wf:
            if hasattr(voice, "synthesize_wav"):
                voice.synthesize_wav(spoken, wf)
            else:
                voice.synthesize(spoken, wf)
        return out_path

    @staticmethod
    def play(wav_path: str | Path) -> None:
        if os.name == "nt":
            import winsound
            winsound.PlaySound(str(wav_path), winsound.SND_FILENAME)
        else:
            subprocess.run(["aplay", str(wav_path)], check=False)

    def say(self, text: str) -> Path:
        path = self.synthesize(text)
        self.play(path)
        return path
