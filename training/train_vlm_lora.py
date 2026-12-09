"""LoRA fine-tune SmolVLM-500M-Instruct for Persian image captioning / description."""

import argparse
import json
import os
import random
from pathlib import Path

# transformers 5.x async weight loading segfaults on Windows/Python 3.15
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]

USER_INSTRUCTION = "این تصویر را به زبان فارسی توصیف کن."


class CaptionDataset(Dataset):
    def __init__(self, rows, root: Path):
        self.rows = rows
        self.root = root

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        img = Image.open(self.root / r["image"]).convert("RGB")
        return {"image": img, "caption": r["text"]}


class VLMCollator:
    def __init__(self, processor):
        self.processor = processor
        self.tok = processor.tokenizer

    def _conversation(self, caption=None, with_answer=False):
        msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": USER_INSTRUCTION}]}]
        if with_answer:
            msg.append({"role": "assistant", "content": [{"type": "text", "text": caption}]})
        return self.processor.apply_chat_template(msg, add_generation_prompt=not with_answer, tokenize=False)

    def __call__(self, features):
        full_texts, prompt_texts, images = [], [], []
        for f in features:
            images.append(f["image"])
            full_texts.append(self._conversation(f["caption"], with_answer=True))
            prompt_texts.append(self._conversation(with_answer=False))

        full = self.processor(text=full_texts, images=images, return_tensors="pt", padding=True)
        prompt = self.processor(text=prompt_texts, images=images, return_tensors="pt", padding=True)

        labels = full["input_ids"].clone()
        for i in range(labels.shape[0]):
            p = prompt["input_ids"][i]
            p_mask = prompt["attention_mask"][i].bool()
            p = p[p_mask]
            m = min(len(p), labels.shape[1])
            labels[i, :m] = -100
        labels[labels == self.tok.pad_token_id] = -100
        full["labels"] = labels
        return full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(ROOT / "models" / "SmolVLM-500M-Instruct"))
    ap.add_argument("--manifest", default=str(ROOT / "data" / "vlm" / "manifest.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "models" / "vlm_lora"))
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--image-size", type=int, default=512)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--no-merge", action="store_true")
    args = ap.parse_args()

    try:
        from transformers import AutoModelForImageTextToText as AutoVLM
    except ImportError:
        from transformers import AutoModelForVision2Seq as AutoVLM
    from transformers import AutoProcessor, Trainer, TrainingArguments
    from peft import LoraConfig, get_peft_model

    bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    processor = AutoProcessor.from_pretrained(args.base)
    if hasattr(processor, "image_processor"):
        processor.image_processor.size = {"longest_edge": args.image_size}
        processor.image_processor.max_image_size = {"longest_edge": args.image_size}

    rows = [json.loads(l) for l in open(args.manifest, encoding="utf-8")]
    random.Random(0).shuffle(rows)
    if args.max_samples:
        rows = rows[:args.max_samples]
    print(f"training pairs: {len(rows)}")

    model = AutoVLM.from_pretrained(
        args.base, torch_dtype=torch.bfloat16 if bf16_ok else torch.float16)
    for p in model.model.vision_model.parameters():
        p.requires_grad = False
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                      task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    targs = TrainingArguments(
        output_dir=args.out,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=10,
        save_strategy="steps",
        save_steps=400,
        save_total_limit=2,
        bf16=bf16_ok,
        fp16=not bf16_ok,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=0,
        remove_unused_columns=False,
        report_to=[],
    )

    trainer = Trainer(model=model, args=targs,
                      train_dataset=CaptionDataset(rows, Path(args.manifest).parent),
                      data_collator=VLMCollator(processor))
    trainer.train()
    adapter_dir = Path(args.out) / "adapter"
    trainer.save_model(str(adapter_dir))
    processor.save_pretrained(str(adapter_dir))
    print("adapter saved to", adapter_dir)

    if not args.no_merge:
        import gc
        from peft import PeftModel
        del trainer, model
        gc.collect()
        torch.cuda.empty_cache()
        print("merging adapter on CPU ...")
        base = AutoVLM.from_pretrained(args.base, torch_dtype=torch.float16,
                                        device_map="cpu")
        merged = PeftModel.from_pretrained(base, str(adapter_dir))
        merged = merged.merge_and_unload()
        merged_dir = Path(args.out) / "merged"
        merged.save_pretrained(str(merged_dir), safe_serialization=True)
        processor.save_pretrained(str(merged_dir))
        print("merged saved to", merged_dir)


if __name__ == "__main__":
    main()
