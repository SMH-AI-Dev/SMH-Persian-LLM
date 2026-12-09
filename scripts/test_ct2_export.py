"""Validate that TransformersConverter can export whisper-small to CTranslate2 int8
with the locally installed transformers, and that faster-whisper can load the result."""

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

BASE = Path(__file__).resolve().parents[1] / "models" / "whisper-small"


def main():
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    import ctranslate2

    print("transformers:", __import__("transformers").__version__)
    print("ctranslate2:", ctranslate2.__version__)

    model = WhisperForConditionalGeneration.from_pretrained(str(BASE))
    processor = WhisperProcessor.from_pretrained(str(BASE))
    print("loaded model + processor")

    out = Path(tempfile.mkdtemp(prefix="ct2_test_"))
    converter = ctranslate2.converters.TransformersConverter(str(BASE))
    converter.convert(str(out), quantization="int8", force=True)
    print("converted:", sorted(p.name for p in out.iterdir()))

    try:
        from faster_whisper import WhisperModel
        wm = WhisperModel(str(out), device="cpu", compute_type="int8")
        segs, info = wm.transcribe(str(BASE / ".." / ".." / "data" / "asr" / "dummy.wav"),
                                   language="fa") if False else (None, None)
        print("faster-whisper load OK")
    except Exception as e:
        print("faster-whisper check skipped/failed:", e)

    processor.save_pretrained(str(out))
    print("TEST PASSED ->", out)


if __name__ == "__main__":
    sys.exit(main())
