# دیتاست‌های استفاده‌شده در SMH-Persian-LLM

همه منابع از Hugging Face انتخاب شده‌اند؛ فقط بخش‌های لازم (shard/subset) دانلود شده تا بسته نهایی کم‌حجم بماند.

## متن و دستورها (LLM)
| دیتاست | شناسه HF | حجم استفاده‌شده | کاربرد | مجوز |
|---|---|---|---|---|
| Persian Alpaca (cleaned) | `iamshnoo/alpaca-cleaned-persian` | ~6K نمونه | دستورالعمل عمومی | Apache-2.0 |
| Persian Alpaca (deep clean) | `myrkur/persian-alpaca-deep-clean` | ~4K نمونه | دستورالعمل عمومی | CC-BY-4.0 |
| Persian Instructions | `ErfanMoosaviMonazzah/persian-instructions` | ~1.5K نمونه | دستورالعمل/تکمیل | MIT |
| Aya Persian Instruct | `MaziyarPanahi/aya_collection_persian_instruct` | ~4K نمونه | مکالمه چنددوره‌ای | Apache-2.0 |
| FarsInstruct | `ParsiAI/FarsInstruct` | ۱ شارد (نمونه‌برداری) | ارزیابی/تنوع وظایف | CC-BY-4.0 |
| نمونه‌های هویتی | ساخت پروژه | ~40 نمونه | معرفی سازنده | — |

## گفتار (ASR: Whisper-small)
| دیتاست | شناسه HF | حجم استفاده‌شده | توضیح | مجوز |
|---|---|---|---|---|
| Common Voice 17 فارسی | `MohammadGholizadeh/common-voice-17-farsi` | ۴ شارد (~۷ ساعت) | گفتار متنوع داوطلبان | CC0 |
| Mana-TTS | `MahtaFetrat/Mana-TTS` | ۲ شارد (~۵ ساعت) | گفتار استودیویی چندگوینده | CC-BY-NC-4.0 |
| FLEURS فارسی | `google/fleurs` (fa_ir) | split آموزش | گفتار خوانده‌شده چندزبانه | CC-BY-4.0 |
| YouTube ASR فارسی | `pourmand1376/asr-farsi-youtube-chunked-30-seconds` | ۱ شارد | گفتار واقعی یوتیوب | CC-BY-4.0 |

> توجه: ترکیب حدود ۱۵–۲۰ ساعت گفتار برای fine-tune کوچک Whisper-small کافی است؛ برای بهترین نتیجه می‌توانید شاردهای بیشتری اضافه کنید (اسکریپت `training/prepare_asr_data.py` سقف ساعت‌ها را پارامتر دارد).

## تصویر–متن (VLM: SmolVLM-500M)
| دیتاست | شناسه HF | حجم استفاده‌شده | توضیح | مجوز |
|---|---|---|---|---|
| COCO/Flickr فارسی | `hezarai/coco-flickr-fa` | ۲ شارد (~۶–۸K جفت) | کپشن فارسی تصاویر واقعی | CC-BY-4.0 |

## گفتار خروجی (TTS)
| منبع | شناسه HF | توضیح | مجوز |
|---|---|---|---|
| Piper voices | `rhasspy/piper-voices` | صداهای `fa_IR-amir-medium` و `fa_IR-ganji_adabi-medium` (ONNX) | MIT |

## زیرساخت مدل‌های پایه
- LLM: `Qwen/Qwen2.5-1.5B-Instruct` (Apache-2.0)
- ASR: `openai/whisper-small` (MIT)
- VLM: `HuggingFaceTB/SmolVLM-500M-Instruct` (Apache-2.0)

## راهنمای افزودن دیتاست
1. شناسه دیتاست را به `scripts/download_priority.py` بیفزایید (فقط shardهای لازم).
2. برای متن: `training/prepare_llm_data.py` را با ستون‌های مناسب گسترش دهید.
3. برای گفتار: `training/prepare_asr_data.py` کلیدهای متن/صدا را به‌طور خودکار تشخیص می‌دهد.
4. برای تصویر: `training/prepare_vlm_data.py` ستون‌های رایج (`image`, `captions`) را پشتیبانی می‌کند.

## بررسی مخزن alipyth (Ali Jahani / tarfandoon)
منبع: https://github.com/alipyth و https://huggingface.co/tarfandoon — بررسی‌شده در ۲۰۲۶-۱۲-۰۹.

| مورد | نوع | وضعیت | ارزش برای این پروژه |
|---|---|---|---|
| `tarfandoon/adabi` | مدل ۷B (فاین‌تیون `unsloth/qwen2.5-7b-bnb-4bit`) | روی HF، ~۴GB | **از پایه فارسی نیست**؛ برای بسته ۲GB مناسب نیست |
| `tarfandoon/alpaca_persian_adabi` | دیتاست ۱٬۶۵۰ ردیفی (۵۱۷KB) | دانلود شد → `datasets/alpaca_persian_adabi/adabi.csv` | نقل‌قول + پرسش؛ ستون پاسخ ندارد؛ فقط مرجع/متن ادبی |
| `alipyth/Nano-gpt-farsi` | کد GPT آموزشی (۴ لایه، d=256) | دانلود شد → `third_party/Nano-gpt-farsi-main/` | فقط آموزشی؛ وزن منتشرشده ندارد |
| `alipyth/persian_llm_finetune` | نوتبوک Unsloth + Ollama | دانلود شد → `third_party/persian_llm_finetune-main/` | مرجع آموزشی فاین‌تیون فارسی |
| `alipyth/laya-persian-benchmark` | بنچمارک ۶۴ پیام (Laya) | دانلود شد → `third_party/laya-persian-benchmark-main/` | ارزیابی مدل تصمیم‌گیر؛ برای چت بی‌ربط |
| `alipyth/HARRAF` | ریپوی خالی | — | مدلش Space هاگینگ‌فیس «Harraf» روی `adabi` است |
| `tarfandoon/laya-fa-support` | مدل تصمیم‌گیر ۰.۳B | روی HF | طبقه‌بندی تیکت پشتیبانی؛ LLM مولد نیست |

> نتیجه: در این مخزن مدل زبانی «از صفر فارسی» با وزن منتشرشده وجود ندارد؛ تنها مدل از صفر، `Nano-gpt-farsi` است که کد آموزشی کوچک (برنامه‌نویسی) است.
