# SMH-Persian-LLM

دستیار هوش مصنوعی چندوجهی متخصص زبان فارسی: گفتگو، تبدیل گفتار به متن، تولید گفتار با تلفظ صحیح، و توصیف تصویر و ویدیو — با مجموع حجم حدود ۲ گیگابایت.

## سازنده
- 👤 **Seyed Mehdi Hosseini** (سید مهدی حسینی)
- 💻 Computer Software Engineer and AI specialist
- 📧 dev.smh.ai@gmail.com
- 📱 +98 902 491 2785
- 🤗 https://huggingface.co/SMH-DEV-AI/
- 💻 https://github.com/SMH-AI-Dev/
- 💼 https://www.linkedin.com/in/SMH-DEV-AI

## صفحه‌های رسمی
- 🤗 مدل: https://huggingface.co/SMH-DEV-AI/SMH-Persian-LLM
- 📚 دیتاست: https://huggingface.co/datasets/SMH-DEV-AI/SMH-Persian-LLM-Dataset
- 💻 کد: https://github.com/SMH-AI-Dev/SMH-Persian-LLM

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

## نصب
```bash
python -m pip install -e .
# برای اجرای GGUF باینری‌های llama.cpp را در tools/llama.cpp قرار دهید:
python packaging/get_llama_cpp.py
```

## استفاده
```bash
smh-persian info
smh-persian ask "خودت را معرفی کن"
smh-persian chat
smh-persian transcribe audio.mp3
smh-persian speak "سلام، تلفظ درست فارسی" --play
smh-persian describe photo.jpg
smh-persian describe video.mp4 --frames 8
smh-persian voice recording.wav -o reply.wav
smh-persian serve    # رابط وب Gradio روی http://127.0.0.1:7860
```

## ساخت مجدد مدل (خط لوله آموزش)
```bash
python scripts/download_priority.py          # دانلود شاردهای لازم از HF
python training/prepare_llm_data.py          # داده دستوری فارسی
python training/train_llm_qlora.py --epochs 1
python training/prepare_asr_data.py          # تبدیل گفتار به wav + manifest
python training/train_whisper_fa.py --epochs 2
python training/prepare_vlm_data.py          # جفت‌های تصویر-کپشن فارسی
python training/train_vlm_lora.py --epochs 1
python packaging/convert_gguf.py             # GGUF Q4_K_M برای LLM و VLM
python packaging/build_bundle.py             # بسته نهایی + manifest + کارت مدل
```

### آموزش ابری (روی GPU رایگان)
اگر GPU محلی آزاد نیست، از بسته `cloud/` استفاده کنید:
- `cloud/SMH_Persian_LLM_kaggle.ipynb` — نوتبوک آماده Kaggle/Colab برای هر سه مدل
- `cloud/dist/smh_persian_llm_cloud.zip` — بسته آپلود (اسکریپت‌ها + داده آموزش)
- راهنمای فارسی: [cloud/README_FA.md](cloud/README_FA.md)

## ساختار پروژه
```
src/smh_persian_llm/   پکیج اجرایی (llm, asr, tts, vlm, pipeline, cli, server)
training/              اسکریپت‌های آماده‌سازی داده و آموزش
packaging/             GGUF، ساخت بسته و آپلود HF
docs/                  مستندات و فهرست دیتاست‌ها
models/SMH-Persian-LLM بسته نهایی محلی
```

## دیتاست‌ها
فهرست کامل منابع، حجم و مجوز: [docs/DATASETS.md](docs/DATASETS.md)

## محدودیت‌ها
- مدل ۱.۵B است؛ در دانش تخصصی و استدلال پیچیده محدودیت دارد.
- کیفیت توصیف ویدیو به تعداد/کیفیت فریم‌های نمونه‌برداری‌شده وابسته است.
- دقت تلفظ به نرمال‌سازی متن ورودی بستگی دارد (اعداد، نشانه‌ها و واژه‌های خارجی).

## مجوز
Apache-2.0 — مدل‌های پایه مجوز خود را دارند (Qwen2.5: Apache-2.0، Whisper: MIT، Piper: MIT، SmolVLM: Apache-2.0).
