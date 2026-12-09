"""QLoRA fine-tuning of Qwen2.5-1.5B-Instruct on the curated Persian instructions."""

import argparse
import gc
import json
import os
import sys
from pathlib import Path

# transformers 5.x async weight loading segfaults on Windows/Python 3.15
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smh_persian_llm.persona import SYSTEM_PROMPT  # noqa: E402


def load_samples(path: str, max_samples: int = 0):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    if max_samples:
        rows = rows[:max_samples]
    return rows


def _ids(out):
    if hasattr(out, "keys") and "input_ids" in out.keys():
        return list(out["input_ids"])
    if out and isinstance(out[0], list):
        out = out[0]
    return list(out)


def tokenize_sample(tokenizer, messages, seq_len):
    if not messages or messages[0].get("role") != "system":
        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + messages
    full = _ids(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False))
    prompt = _ids(tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True))
    if len(full) > seq_len:
        full = full[:seq_len]
    prompt_len = min(len(prompt), len(full))
    labels = [-100] * prompt_len + full[prompt_len:]
    if all(l == -100 for l in labels):
        return None
    return {"input_ids": full, "labels": labels, "attention_mask": [1] * len(full)}


class Collator:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        maxlen = max(len(f["input_ids"]) for f in features)
        input_ids, labels, attn = [], [], []
        for f in features:
            pad = maxlen - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad)
            attn.append(f["attention_mask"] + [0] * pad)
            labels.append(f["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(ROOT / "models" / "Qwen2.5-1.5B-Instruct"))
    ap.add_argument("--train", default=str(ROOT / "data" / "llm_train.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "models" / "llm_qlora"))
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--no-merge", action="store_true")
    args = ap.parse_args()

    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                              Trainer, TrainingArguments)
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    torch.backends.cuda.matmul.allow_tf32 = True
    bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    rows = load_samples(args.train, args.max_samples)
    encoded = []
    for r in rows:
        e = tokenize_sample(tokenizer, r["messages"], args.seq_len)
        if e:
            encoded.append(e)
    print(f"tokenized {len(encoded)} / {len(rows)} samples; seq_len={args.seq_len}")
    if not encoded:
        raise SystemExit("No usable samples.")

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16 if bf16_ok else torch.float16)
    model = AutoModelForCausalLM.from_pretrained(
        args.base, quantization_config=bnb, device_map={"": 0},
        attn_implementation="sdpa", torch_dtype=torch.bfloat16 if bf16_ok else torch.float16)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    targs = TrainingArguments(
        output_dir=args.out,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=10,
        save_strategy="steps",
        save_steps=400,
        save_total_limit=2,
        bf16=bf16_ok,
        fp16=not bf16_ok,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_grad_norm=1.0,
        dataloader_num_workers=0,
        remove_unused_columns=False,
        report_to=[],
    )

    trainer = Trainer(model=model, args=targs, train_dataset=encoded,
                      data_collator=Collator(tokenizer.pad_token_id))
    trainer.train()
    adapter_dir = Path(args.out) / "adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print("adapter saved to", adapter_dir)

    if not args.no_merge:
        del trainer, model
        gc.collect()
        torch.cuda.empty_cache()
        from peft import PeftModel
        print("merging adapter on CPU ...")
        base = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.float16,
                                                    device_map="cpu")
        merged = PeftModel.from_pretrained(base, str(adapter_dir))
        merged = merged.merge_and_unload()
        merged_dir = Path(args.out) / "merged"
        merged.save_pretrained(str(merged_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(merged_dir))
        print("merged model saved to", merged_dir)


if __name__ == "__main__":
    main()
