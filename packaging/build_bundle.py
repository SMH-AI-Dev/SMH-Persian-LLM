"""Assemble the final local SMH-Persian-LLM bundle with manifest and model card."""

import json
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "models" / "SMH-Persian-LLM"

CREATOR = {
    "name": "Seyed Mehdi Hosseini",
    "name_fa": "سید مهدی حسینی",
    "role": "Computer Software Engineer and AI specialist",
    "role_fa": "مهندس نرم‌افزار کامپیوتر و متخصص هوش مصنوعی",
    "email": "dev.smh.ai@gmail.com",
    "phone": "+98 902 491 2785",
    "huggingface": "https://huggingface.co/SMH-DEV-AI/",
    "github": "https://github.com/SMH-AI-Dev/",
    "linkedin": "https://www.linkedin.com/in/SMH-DEV-AI",
}


def dir_size(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def human(n):
    for unit in ["B", "KB", "MB", "GB"]:
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


def main():
    BUNDLE.mkdir(parents=True, exist_ok=True)

    tts_src = ROOT / "models" / "piper_fa_voices"
    tts_dst = BUNDLE / "tts"
    if tts_src.exists():
        for src in (tts_src / "fa").rglob("*"):
            if src.is_file() and src.suffix in {".onnx", ".json", ".md"}:
                rel = src.relative_to(tts_src)
                dst = tts_dst / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    shutil.copy2(src, dst)

    components = {
        "llm": {"path": "llm", "desc": "Persian instruction-tuned Qwen2.5-1.5B-Instruct (QLoRA merged, GGUF Q4_K_M)",
                "base": "Qwen/Qwen2.5-1.5B-Instruct", "license": "apache-2.0"},
        "vision": {"path": "vision", "desc": "Persian-tuned SmolVLM-500M-Instruct (LoRA merged, GGUF Q4_K_M + mmproj f16)",
                   "base": "HuggingFaceTB/SmolVLM-500M-Instruct", "license": "apache-2.0"},
        "asr": {"path": "asr", "desc": "Whisper-small fine-tuned on Persian speech (CTranslate2 int8)",
                "base": "openai/whisper-small", "license": "mit"},
        "tts": {"path": "tts", "desc": "Piper Persian voices (fa_IR amir & ganji_adabi, ONNX, espeak-ng phonemes)",
                "base": "rhasspy/piper-voices", "license": "mit"},
    }
    for c in components.values():
        p = BUNDLE / c["path"]
        c["size_bytes"] = dir_size(p)
        c["size"] = human(c["size_bytes"])

    manifest = {
        "name": "SMH-Persian-LLM",
        "version": "1.0.0",
        "language": ["fa"],
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "creator": CREATOR,
        "components": components,
        "total_size_bytes": sum(c["size_bytes"] for c in components.values()),
        "total_size": human(sum(c["size_bytes"] for c in components.values())),
        "capabilities": ["persian-chat", "speech-to-text", "text-to-speech",
                         "image-captioning", "video-understanding"],
        "license": "apache-2.0",
    }
    (BUNDLE / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (BUNDLE / "creator.json").write_text(json.dumps(CREATOR, ensure_ascii=False, indent=2), encoding="utf-8")

    card = f"""---
language: [fa]
license: apache-2.0
library_name: llama.cpp
pipeline_tag: text-generation
tags: [persian, farsi, qwen2.5, whisper, piper, smolvlm, asr, tts, multimodal, gguf]
---
# SMH-Persian-LLM

دستیار هوش مصنوعی چندوجهی متخصص زبان فارسی: گفتگو، تبدیل گفتار به متن، تولید گفتار با تلفظ صحیح، و توصیف تصویر و ویدیو.

## سازنده
- 👤 **{CREATOR['name']}** ({CREATOR['name_fa']})
- 💻 {CREATOR['role']}
- 📧 {CREATOR['email']}
- 📱 {CREATOR['phone']}
- 🤗 {CREATOR['huggingface']}
- 💻 {CREATOR['github']}
- 💼 {CREATOR['linkedin']}

## اجزا (مجموع: {manifest['total_size']})
| بخش | مدل پایه | حجم | توضیح |
|---|---|---|---|
| LLM | {components['llm']['base']} | {components['llm']['size']} | {components['llm']['desc']} |
| بینایی | {components['vision']['base']} | {components['vision']['size']} | {components['vision']['desc']} |
| گفتار→متن | {components['asr']['base']} | {components['asr']['size']} | {components['asr']['desc']} |
| متن→گفتار | {components['tts']['base']} | {components['tts']['size']} | {components['tts']['desc']} |

## اجرا
```bash
pip install -e .
smh-persian ask "سلام، خودت را معرفی کن"
smh-persian transcribe audio.mp3
smh-persian speak "تلفظ درست فارسی"
smh-persian describe image.jpg
smh-persian describe video.mp4
smh-persian serve   # رابط وب Gradio
```
پیش‌نیاز اجرا با GGUF: باینری‌های llama.cpp در `tools/llama.cpp` (نسخه CUDA یا CPU) و `HF_HOME` اختیاری.

## داده‌های آموزش
FarsInstruct، aya_collection_persian_instruct، alpaca-cleaned-persian، persian-alpaca-deep-clean،
persian-instructions (متن)؛ Common Voice 17 فارسی، Mana-TTS، FLEURS فارسی، ASR یوتیوبی (گفتار)؛
coco-flickr-fa (تصویر-متن). جزئیات و مجوزها در `docs/DATASETS.md`.

## محدودیت‌ها
- مدل کوچک است و ممکن است در دانش تخصصی یا استدلال پیچیده خطا کند.
- کیفیت توصیف ویدیو به نمونه‌برداری فریم وابسته است.
- برای تلفظ بهتر، اعداد و نشانه‌ها پیش از TTS به‌صورت خودکار به واژه تبدیل می‌شوند.

## مجوز
Apache-2.0 (به‌جز اجزای پایه که مجوز خودشان را دارند؛ Whisper: MIT، Piper: MIT).
"""
    (BUNDLE / "README.md").write_text(card, encoding="utf-8")
    (BUNDLE / "MODEL_CARD.md").write_text(card, encoding="utf-8")

    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
