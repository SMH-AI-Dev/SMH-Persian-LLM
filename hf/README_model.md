---
language:
  - fa
license: apache-2.0
library_name: llama.cpp
pipeline_tag: text-generation
tags:
  - persian
  - farsi
  - qwen2.5
  - whisper
  - piper
  - smolvlm
  - asr
  - tts
  - multimodal
  - gguf
  - conversational
base_model:
  - Qwen/Qwen2.5-1.5B-Instruct
---

# SMH-Persian-LLM

دستیار هوش مصنوعی چندوجهی متخصص زبان فارسی: گفتگو، تبدیل گفتار به متن، تولید گفتار با تلفظ صحیح، و توصیف تصویر و ویدیو — با مجموع حجم حدود ۲ گیگابایت.

> **وضعیت:** نسخه ۱.۰.۰ — وزن‌های GGUF پس از پایان آموزش ابری (QLoRA روی GPU T4) به این صفحه اضافه می‌شوند. این صفحه پیش از انتشار وزن‌ها ساخته شده است.

## سازنده
- 👤 **Seyed Mehdi Hosseini** (سید مهدی حسینی)
- 💻 Computer Software Engineer and AI specialist
- 📧 dev.smh.ai@gmail.com
- 📱 +98 902 491 2785
- 🤗 https://huggingface.co/SMH-DEV-AI/
- 💻 https://github.com/SMH-AI-Dev/
- 💼 https://www.linkedin.com/in/SMH-DEV-AI

## قابلیت‌ها
- **گفتگوی فارسی**: Qwen2.5-1.5B-Instruct با QLoRA روی داده‌های دستوری فارسی
- **گفتار → متن**: Whisper-small فاین‌تیون‌شده روی گفتار فارسی (CTranslate2 int8)
- **متن → گفتار با تلفظ صحیح**: Piper فارسی + نرمال‌سازی متن و تبدیل اعداد به واژه
- **تصویر و ویدیو**: SmolVLM-500M فاین‌تیون‌شده روی کپشن فارسی + استخراج فریم و رونوشت صدا با ffmpeg/ASR

## اجزای بسته
| بخش | مدل پایه | فرمت | حجم تقریبی |
|---|---|---|---|
| LLM | Qwen2.5-1.5B-Instruct | GGUF Q4_K_M | ~1.0 GB |
| بینایی | SmolVLM-500M-Instruct | GGUF Q4 + mmproj | ~0.5 GB |
| ASR | Whisper-small فارسی | CTranslate2 int8 | ~0.25 GB |
| TTS | Piper fa_IR (amir/ganji_adabi) | ONNX | ~0.13 GB |

## استفاده
```bash
pip install -e .
smh-persian ask "خودت را معرفی کن"
smh-persian chat
smh-persian transcribe audio.mp3
smh-persian speak "سلام، تلفظ درست فارسی" --play
smh-persian describe photo.jpg
smh-persian describe video.mp4 --frames 8
smh-persian serve    # رابط وب Gradio روی http://127.0.0.1:7860
```
پیش‌نیاز اجرا با GGUF: باینری‌های llama.cpp در `tools/llama.cpp`.

## داده‌های آموزش
دیتاست دستوری: [SMH-DEV-AI/SMH-Persian-LLM-Dataset](https://huggingface.co/datasets/SMH-DEV-AI/SMH-Persian-LLM-Dataset) (۱۵٬۱۷۳ نمونه)؛
گفتار: Common Voice 17 فارسی، Mana-TTS، FLEURS فارسی، ASR یوتیوبی؛ تصویر: coco-flickr-fa.

## پیکربندی آموزش
- QLoRA 4-bit (nf4، double quant، compute bf16/fp16)، r=16، alpha=32
- seq 1152، batch 2، grad-accum 8، 1 epoch، lr 2e-4، scheduler cosine
- Whisper-small: fp16، ۲ epoch، خروجی CT2 int8
- SmolVLM-500M: LoRA (vision frozen)، 1 epoch، 512px

## محدودیت‌ها
- مدل ۱.۵B است؛ در دانش تخصصی و استدلال پیچیده محدودیت دارد.
- کیفیت توصیف ویدیو به تعداد/کیفیت فریم‌های نمونه‌برداری‌شده وابسته است.
- دقت تلفظ به نرمال‌سازی متن ورودی بستگی دارد (اعداد، نشانه‌ها و واژه‌های خارجی).

## مجوز
Apache-2.0 — مدل‌های پایه مجوز خود را دارند (Qwen2.5: Apache-2.0، Whisper: MIT، Piper: MIT، SmolVLM: Apache-2.0).
