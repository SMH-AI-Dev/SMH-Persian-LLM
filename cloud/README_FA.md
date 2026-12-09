# آموزش ابری SMH-Persian-LLM (Kaggle / Colab)

این پوشه برای آموزش مدل روی **GPU رایگان ابری** آماده شده است، چون GPU لپ‌تاپ (۶ گیگ) توسط runtime محلی Qoder اشغال است.

## محتویات

- `SMH_Persian_LLM_kaggle.ipynb` — نوتبوک آموزش سه بخش: LLM (QLoRA)، ASR (Whisper)، VLM (SmolVLM)
- `dist/smh_persian_llm_cloud.zip` — بسته‌ای که باید آپلود کنید (شامل اسکریپت‌ها، کد نرمال‌سازی فارسی و داده آموزش «llm_train.jsonl»)

## گام‌به‌گام در Kaggle (پیشنهادی)

1. وارد [kaggle.com](https://www.kaggle.com) شوید → **Datasets → New Dataset** → فایل `dist/smh_persian_llm_cloud.zip` را آپلود کنید (نام: `smh-persian-llm-cloud`).
2. **Create → New Notebook** → از منوی File گزینه Import Notebook را بزنید و `SMH_Persian_LLM_kaggle.ipynb` را بارگذاری کنید.
3. در پنل راست: **Accelerator = GPU T4 ×2** و **Internet = On**.
4. از دکمه Add Input، دیتاست `smh-persian-llm-cloud` خودتان را اضافه کنید.
5. سلول‌ها را **به ترتیب** اجرا کنید. توصیه: هر مرحله را در یک Session جدا (چون سقف ۱۲ ساعته).
6. در پایان هر مرحله یک zip در `/kaggle/working` ساخته می‌شود؛ از پنل **Output** دانلودشان کنید:
   - `smh_llm_adapter.zip` (حدود ۷۰ مگابایت)
   - `smh_whisper_ct2.zip` (حدود ۲۵۰ مگابایت)
   - `smh_vlm_adapter.zip` (حدود ۳۰ مگابایت)
7. این سه فایل را به جلسه ساخت مدل در Qoder بدهید؛ ادغام (merge)، تبدیل به GGUF، ساخت TTS و بسته نهایی همان‌جا انجام می‌شود.

## گام‌به‌گام در Colab (جایگزین)

1. [colab.research.google.com](https://colab.research.google.com) → Upload notebook.
2. Runtime → Change runtime type → **T4 GPU**.
3. `dist/smh_persian_llm_cloud.zip` را از پنل Files در `/content` آپلود کنید.
4. مثل کگل سلول‌ها را به ترتیب اجرا و فایل‌های `smh_*.zip` را دانلود کنید.

## زمان‌های تقریبی (T4 ۱۶ گیگ)

| مرحله | زمان | خروجی |
|---|---|---|
| LLM QLoRA (۱۵k نمونه) | ۲.۵–۴ ساعت | adapter |
| ASR Whisper (۲۰ ساعت صدا) | ۲–۳ ساعت | CT2 int8 |
| VLM LoRA (۹k تصویر) | ۱–۲ ساعت | adapter |

> اگر در مرحله ASR خطای تبدیل CTranslate2 دیدید، آموزش کامل شده و مدل در `whisper_fa/final` است؛ همان پوشه را zip کنید و بفرستید (تبدیل CT2 را محلی انجام می‌دهیم).
