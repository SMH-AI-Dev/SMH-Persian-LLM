"""Smoke test: 4-bit QLoRA forward/backward on the local Qwen checkpoint."""

import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "Qwen2.5-1.5B-Instruct"


def main():
    print("torch", torch.__version__, "cuda", torch.cuda.is_available())
    if not torch.cuda.is_available():
        sys.exit("CUDA not available")
    print("gpu:", torch.cuda.get_device_name(0), "cap", torch.cuda.get_device_capability(0))

    import bitsandbytes as bnb
    print("bitsandbytes", bnb.__version__)

    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              BitsAndBytesConfig)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16),
        device_map={"": 0}, attn_implementation="sdpa")
    print(f"loaded 4bit in {time.time()-t0:.1f}s, "
          f"vram {torch.cuda.memory_allocated()/2**30:.2f} GiB")

    txt = "سلام! من یک مدل فارسی هستم."
    ids = tok(txt, return_tensors="pt").to("cuda")
    out = model(**ids)
    print("forward logits", tuple(out.logits.shape))

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()
    model.train()
    ids = tok(txt * 20, return_tensors="pt", truncation=True, max_length=512).to("cuda")
    ids["labels"] = ids["input_ids"].clone()

    t1 = time.time()
    out = model(**ids)
    out.loss.backward()
    print(f"train step (no step) ok in {time.time()-t1:.1f}s, loss {out.loss.item():.3f}, "
          f"peak vram {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")


if __name__ == "__main__":
    main()
