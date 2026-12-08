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
