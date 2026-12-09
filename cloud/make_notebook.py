"""Generate the Kaggle/Colab training notebook + cloud bundle files."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

M = "markdown"
C = "code"


def md(text):
    return {"cell_type": M, "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": C, "metadata": {}, "execution_count": None,
            "outputs": [], "source": text.splitlines(keepends=True)}


cells = [
    md("""# SMH-Persian-LLM — آموزش ابری (Kaggle / Colab)

**سازنده:** Seyed Mehdi Hosseini — مهندس نرم‌افزار و متخصص هوش مصنوعی
📧 dev.smh.ai@gmail.com · 🤗 https://huggingface.co/SMH-DEV-AI/ · 🐙 https://github.com/SMH-AI-Dev/

این نوتبوک سه مدل را آموزش می‌دهد:
1. **LLM** — QLoRA روی Qwen2.5-1.5B-Instruct با ~15k نمونه فارسی (۲.۵–۴ ساعت)
2. **ASR** — Whisper-small فارسی + خروجی CTranslate2 int8 (۲–۳ ساعت)
3. **VLM** — LoRA روی SmolVLM-500M برای توصیف تصویر فارسی (۱–۲ ساعت)

**توصیه:** هر مرحله را در یک نشست (Session) جدا اجرا کنید تا سقف زمانی ۱۲ ساعته کگل اذیت نکند.
بین مراحل لازم نیست چیزی حفظ شود؛ فقط Cell نصب و Cell پیدا کردن بسته را دوباره اجرا کنید.
"""),

    md("""## ۰) پیدا کردن بسته آپلودشده
بستهٔ `smh_persian_llm_cloud.zip` را به‌عنوان Dataset (کگل) یا در `/content` (کولب) آپلود کنید."""),
    code("""import os, sys, glob, zipfile, shutil, pathlib

IS_KAGGLE = os.path.exists("/kaggle")
WORK = pathlib.Path("/kaggle/working" if IS_KAGGLE else "/content")
WORK.mkdir(parents=True, exist_ok=True)

cands = (glob.glob("/kaggle/input/**/llm_train.jsonl", recursive=True)
         + glob.glob("/kaggle/input/**/smh_persian_llm_cloud*.zip", recursive=True)
         + glob.glob("/content/**/smh_persian_llm_cloud*.zip", recursive=True)
         + glob.glob("/content/**/llm_train.jsonl", recursive=True))
BUNDLE = None
for c in cands:
    if c.endswith(".jsonl"):
        BUNDLE = pathlib.Path(c).parents[1]
        break
if BUNDLE is None:
    for c in cands:
        if c.endswith(".zip"):
            dst = WORK / "cloud_bundle"
            shutil.rmtree(dst, ignore_errors=True)
            zipfile.ZipFile(c).extractall(dst)
            BUNDLE = dst
            break
assert BUNDLE is not None, "بسته پیدا نشد: zip را به‌عنوان Dataset اضافه کنید"
print("BUNDLE =", BUNDLE)
print(sorted(p.name for p in BUNDLE.iterdir()))
"""),

    code("""import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r",
                str(BUNDLE / "requirements-cloud.txt")], check=True)
import torch, transformers, peft
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
print("transformers", transformers.__version__, "| peft", peft.__version__)
assert torch.cuda.is_available(), "GPU فعال نیست: Settings → Accelerator → GPU T4"
"""),

    md("""## ۱) LLM — QLoRA روی Qwen2.5-1.5B-Instruct  (~۲.۵–۴ ساعت)
خروجی: `llm_qlora/adapter` → در پایان zip می‌شود."""),
    code("""import subprocess, sys
OUT = WORK / "llm_qlora"
cmd = [sys.executable, str(BUNDLE / "training" / "train_llm_qlora.py"),
       "--base", "Qwen/Qwen2.5-1.5B-Instruct",
       "--train", str(BUNDLE / "data" / "llm_train.jsonl"),
       "--out", str(OUT),
       "--seq-len", "1152", "--batch", "2", "--grad-accum", "8",
       "--epochs", "1", "--lr", "2e-4", "--no-merge"]
subprocess.run(cmd, cwd=str(BUNDLE), check=True)
print("adapter:", OUT / "adapter")
"""),
    code("""import subprocess, sys, textwrap
script = textwrap.dedent('''
import sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
adapter = sys.argv[1]
base = "Qwen/Qwen2.5-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(base)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.float16)
m = AutoModelForCausalLM.from_pretrained(base, quantization_config=bnb, device_map="auto")
m = PeftModel.from_pretrained(m, adapter)
prompts = ["سلام! خودت را معرفی کن.",
           "پایتخت ایران کجاست و چه جاذبه‌هایی دارد؟",
           "یک جمله با کلمات «سیب، دریا، خورشید» بساز."]
for p in prompts:
    msgs = [{"role": "system", "content": "تو یک دستیار فارسی‌زبان هستی. پاسخ‌ها را فارسی و روان بده."},
            {"role": "user", "content": p}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(m.device)
    out = m.generate(ids, max_new_tokens=200, do_sample=True, temperature=0.7,
                     top_p=0.9, pad_token_id=tok.eos_token_id)
    print("Q:", p)
    print("A:", tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip())
    print("-" * 60)
''')
open(WORK / "gen_test.py", "w", encoding="utf-8").write(script)
subprocess.run([sys.executable, str(WORK / "gen_test.py"),
                str(WORK / "llm_qlora" / "adapter")], check=True)
"""),
    code("""import shutil
z = shutil.make_archive(str(WORK / "smh_llm_adapter"), "zip",
                        str(WORK / "llm_qlora" / "adapter"))
print("دانلود از Output:", z, round((WORK / "smh_llm_adapter.zip").stat().st_size / 1e6, 1), "MB")
"""),

    md("""## ۲) ASR — Whisper-small فارسی  (~۲–۳ ساعت)
داده‌ها مستقیماً از Hugging Face دانلود می‌شوند (اینترنت باید روشن باشد)."""),
    code("""from huggingface_hub import snapshot_download
DS = BUNDLE / "datasets"
snapshot_download("openai/whisper-small", local_dir=str(BUNDLE / "models" / "whisper-small"),
                  allow_patterns=["config.json", "generation_config.json", "model.safetensors",
                                  "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json",
                                  "vocab.json", "merges.txt", "normalizer.json",
                                  "added_tokens.json", "special_tokens_map.json"])
snapshot_download("MohammadGholizadeh/common-voice-17-farsi", repo_type="dataset",
                  allow_patterns=[f"data/validated-0000{i}-of-00025.parquet" for i in range(4)],
                  local_dir=str(DS / "cv17_fa"))
snapshot_download("MahtaFetrat/Mana-TTS", repo_type="dataset",
                  allow_patterns=["dataset/dataset_part_060.parquet"],
                  local_dir=str(DS / "mana_tts"))
snapshot_download("google/fleurs", repo_type="dataset",
                  allow_patterns=["parquet-data/fa_ir/*.parquet"],
                  local_dir=str(DS / "fleurs_fa"))
snapshot_download("pourmand1376/asr-farsi-youtube-chunked-30-seconds", repo_type="dataset",
                  allow_patterns=["data/train-00000-of-00031.parquet"],
                  local_dir=str(DS / "youtube_asr_fa"))
print("داده‌ها آماده‌اند")
"""),
    code("""import subprocess, sys
subprocess.run([sys.executable, str(BUNDLE / "training" / "prepare_asr_data.py"),
                "--cv-hours", "8", "--mana-hours", "5",
                "--fleurs-hours", "4", "--youtube-hours", "3"], cwd=str(BUNDLE), check=True)
"""),
    code("""import subprocess, sys
subprocess.run([sys.executable, str(BUNDLE / "training" / "train_whisper_fa.py"),
                "--base", str(BUNDLE / "models" / "whisper-small"),
                "--manifest", str(BUNDLE / "data" / "asr" / "manifest.jsonl"),
                "--out", str(WORK / "whisper_fa"),
                "--ct2", str(WORK / "whisper_ct2"),
                "--epochs", "2", "--batch", "4", "--grad-accum", "4"],
               cwd=str(BUNDLE), check=True)
"""),
    code("""import shutil
z = shutil.make_archive(str(WORK / "smh_whisper_ct2"), "zip", str(WORK / "whisper_ct2"))
print("دانلود از Output:", z, round((WORK / "smh_whisper_ct2.zip").stat().st_size / 1e6, 1), "MB")
"""),

    md("""## ۳) VLM — LoRA روی SmolVLM-500M-Instruct  (~۱–۲ ساعت)"""),
    code("""from huggingface_hub import snapshot_download
snapshot_download("HuggingFaceTB/SmolVLM-500M-Instruct",
                  local_dir=str(BUNDLE / "models" / "SmolVLM-500M-Instruct"),
                  ignore_patterns=["onnx/*", "*.h5", "*.msgpack", "*.ot", "*.tflite"])
snapshot_download("hezarai/coco-flickr-fa", repo_type="dataset",
                  allow_patterns=["data/train-0000[01]-of-00030.parquet"],
                  local_dir=str(BUNDLE / "datasets" / "coco_flickr_fa"))
print("پایه و داده تصویر آماده‌اند")
"""),
    code("""import subprocess, sys
subprocess.run([sys.executable, str(BUNDLE / "training" / "prepare_vlm_data.py"),
                "--max-images", "9000"], cwd=str(BUNDLE), check=True)
"""),
    code("""import subprocess, sys
subprocess.run([sys.executable, str(BUNDLE / "training" / "train_vlm_lora.py"),
                "--base", str(BUNDLE / "models" / "SmolVLM-500M-Instruct"),
                "--manifest", str(BUNDLE / "data" / "vlm" / "manifest.jsonl"),
                "--out", str(WORK / "vlm_lora"),
                "--batch", "1", "--grad-accum", "16",
                "--image-size", "512", "--epochs", "1", "--no-merge"],
               cwd=str(BUNDLE), check=True)
"""),
    code("""import shutil
z = shutil.make_archive(str(WORK / "smh_vlm_adapter"), "zip",
                        str(WORK / "vlm_lora" / "adapter"))
print("دانلود از Output:", z, round((WORK / "smh_vlm_adapter.zip").stat().st_size / 1e6, 1), "MB")
"""),

    md("""## ۴) فایل‌های نهایی
سه zip زیر را از پنل Output کگل (یا Files کولب) دانلود کنید و به جلسه ساخت مدل بدهید:
`smh_llm_adapter.zip` · `smh_whisper_ct2.zip` · `smh_vlm_adapter.zip`"""),
    code("""for p in sorted(WORK.glob("smh_*.zip")):
    print(p.name, round(p.stat().st_size / 1e6, 1), "MB")
"""),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "cells": cells,
}
out = HERE / "SMH_Persian_LLM_kaggle.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", out)
