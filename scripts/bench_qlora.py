"""Measure steady-state QLoRA step time at seq 512 and 1024."""

import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "Qwen2.5-1.5B-Instruct"


def main():
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              BitsAndBytesConfig)
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16),
        device_map={"": 0}, attn_implementation="sdpa")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    model.train()

    text = ("سلام! من یک دستیار هوشمند فارسی هستم و به پرسش‌های کاربران پاسخ می‌دهم. "
            "این جمله برای آزمایش سرعت آموزش مدل تکرار می‌شود. ") * 40

    for seq in (512, 1024):
        ids = tok(text, return_tensors="pt", truncation=True, max_length=seq).to("cuda")
        ids["labels"] = ids["input_ids"].clone()
        torch.cuda.synchronize()
        times = []
        for i in range(4):
            t = time.time()
            out = model(**ids)
            out.loss.backward()
            model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            times.append(time.time() - t)
        steady = sum(times[1:]) / 3
        print(f"seq {seq}: warmup {times[0]:.1f}s, steady {steady:.2f}s/step, "
              f"peak vram {torch.cuda.max_memory_allocated()/2**30:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
