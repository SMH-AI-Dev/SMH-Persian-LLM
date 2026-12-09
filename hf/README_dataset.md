---
language:
  - fa
license: apache-2.0
task_categories:
  - text-generation
task_ids:
  - conversational
pretty_name: SMH-Persian-LLM Instruction Data
size_categories:
  - 10K<n<100K
tags:
  - persian
  - farsi
  - instruction-tuning
  - qwen2.5
---

# دیتاست آموزش SMH-Persian-LLM

داده دستوری فارسی (Farsi instruction data) برای آموزش QLoRA مدل [SMH-Persian-LLM](https://huggingface.co/SMH-DEV-AI/SMH-Persian-LLM) — دستیار هوش مصنوعی چندوجهی متخصص زبان فارسی.

## سازنده
- 👤 **Seyed Mehdi Hosseini** (سید مهدی حسینی)
- 💻 Computer Software Engineer and AI specialist
- 📧 dev.smh.ai@gmail.com
- 📱 +98 902 491 2785
- 🤗 https://huggingface.co/SMH-DEV-AI/
- 💻 https://github.com/SMH-AI-Dev/
- 💼 https://www.linkedin.com/in/SMH-DEV-AI

## ساختار

- فایل اصلی: `data/llm_train.jsonl` — ۱۵٬۱۷۳ نمونه
- هر خط یک شیء JSON:
  ```json
  {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}], "source": "alpaca-cleaned-fa"}
  ```
- پیام `system` ندارد؛ در زمان آموزش، پرامپت هویت سازنده (۲۷۳ توکن) خودکار تزریق می‌شود.

## منابع و ترکیب

| منبع | ردیف | توضیح |
|---|---|---|
| `alpaca-cleaned-fa` | ۵٬۹۶۳ | Alpaca پاک‌سازی‌شده فارسی |
| `persian-alpaca-deep-clean` | ۳٬۹۶۴ | نسخه عمیق/بازبینی‌شده فارسی Alpaca |
| `aya-fa-instruct` | ۳٬۹۵۰ | نمونه‌های فارسی Aya Collection |
| `persian-instructions` | ۱٬۲۵۶ | دستورهای متنوع فارسی |
| `identity` | ۴۰ | معرفی سازنده و هویت مدل (ساخته‌شده) |

داده‌های خام از مخازن عمومی Hugging Face جمع‌آوری و به قالب گفتگو تبدیل شده‌اند. دیتاست ادبی مکمل [tarfandoon/alpaca_persian_adabi](https://huggingface.co/datasets/tarfandoon/alpaca_persian_adabi) فقط به‌عنوان مرجع بررسی شده است و در آموزش استفاده نشده.

## استفاده

```python
from datasets import load_dataset

ds = load_dataset("SMH-DEV-AI/SMH-Persian-LLM-Dataset", data_files="data/llm_train.jsonl", split="train")
print(ds[0]["messages"])
```

## آموزش مرتبط

- مبتنی بر `Qwen/Qwen2.5-1.5B-Instruct`
- QLoRA 4-bit (nf4, double quant)، r=16، alpha=32، همه ماژول‌های projection
- seq 1152، batch 2، grad-accum 8، 1 epoch، lr 2e-4

## مجوز

Apache-2.0. داده‌های منبع، مجوز خود را دارند (عمدتاً Apache-2.0/CC-BY-4.0).
