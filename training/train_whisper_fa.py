"""Fine-tune Whisper-small on Persian speech, then export CTranslate2 int8."""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]


class SpeechDataset(Dataset):
    def __init__(self, rows, data_root: Path):
        self.rows = rows
        self.root = data_root

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        wav, _ = sf.read(str(self.root / r["audio"]), dtype="float32")
        return {"wav": wav, "text": r["text"]}


class Collator:
    def __init__(self, processor):
        self.processor = processor
        self.prefix = processor.tokenizer.convert_tokens_to_ids(
            ["<|fa|>", "<|transcribe|>", "<|notimestamps|>"])

    def __call__(self, features):
        feats = self.processor.feature_extractor(
            [f["wav"] for f in features], sampling_rate=16000, return_tensors="np",
            padding="max_length", max_length=3000, truncation=True)
        labels = [self.prefix + self.processor.tokenizer(f["text"]).input_ids[:444]
                  for f in features]
        maxlen = max(len(l) for l in labels)
        lab = np.full((len(labels), maxlen), -100, dtype=np.int64)
        for i, l in enumerate(labels):
            lab[i, :len(l)] = l
        return {
            "input_features": torch.tensor(feats.input_features, dtype=torch.float32),
            "labels": torch.tensor(lab, dtype=torch.long),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(ROOT / "models" / "whisper-small"))
    ap.add_argument("--manifest", default=str(ROOT / "data" / "asr" / "manifest.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "models" / "whisper_fa"))
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--eval-samples", type=int, default=80)
    ap.add_argument("--ct2", default=str(ROOT / "models" / "SMH-Persian-LLM" / "asr"))
    ap.add_argument("--no-ct2", action="store_true")
    args = ap.parse_args()

    from transformers import (WhisperForConditionalGeneration, WhisperProcessor,
                              Seq2SeqTrainer, Seq2SeqTrainingArguments)

    rows = [json.loads(l) for l in open(args.manifest, encoding="utf-8")]
    random.Random(0).shuffle(rows)
    if args.max_samples:
        rows = rows[:args.max_samples]
    n_eval = min(args.eval_samples, max(1, len(rows) // 50))
    eval_rows, train_rows = rows[:n_eval], rows[n_eval:]
    data_root = Path(args.manifest).parent
    print(f"train={len(train_rows)} eval={len(eval_rows)}")

    processor = WhisperProcessor.from_pretrained(args.base)
    model = WhisperForConditionalGeneration.from_pretrained(args.base)
    try:
        model.generation_config.language = "fa"
        model.generation_config.task = "transcribe"
        model.generation_config.forced_decoder_ids = None
    except Exception as e:
        print("generation_config tweak skipped:", e)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.to("cuda" if torch.cuda.is_available() else "cpu")

    targs = Seq2SeqTrainingArguments(
        output_dir=args.out,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        warmup_steps=200,
        lr_scheduler_type="linear",
        logging_steps=20,
        save_strategy="steps",
        save_steps=300,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        predict_with_generate=False,
        eval_strategy="no",
        dataloader_num_workers=0,
        report_to=[],
        remove_unused_columns=False,
    )

    trainer = Seq2SeqTrainer(
        model=model, args=targs,
        train_dataset=SpeechDataset(train_rows, data_root),
        data_collator=Collator(processor),
    )
    trainer.train()
    best_dir = Path(args.out) / "final"
    trainer.save_model(str(best_dir))
    processor.save_pretrained(str(best_dir))
    print("whisper saved to", best_dir)

    if not args.no_ct2:
        from ctranslate2.converters import TransformersConverter
        ct2_dir = Path(args.ct2)
        ct2_dir.mkdir(parents=True, exist_ok=True)
        print("exporting CTranslate2 int8 ->", ct2_dir)
        TransformersConverter(str(best_dir)).convert(str(ct2_dir), quantization="int8", force=True)
        print("CT2 export done")

    if eval_rows:
        import jiwer
        sub = eval_rows[: min(30, len(eval_rows))]
        refs, hyps = [], []
        for r in sub:
            wav, _ = sf.read(str(data_root / r["audio"]), dtype="float32")
            feats = processor.feature_extractor(wav, sampling_rate=16000, return_tensors="pt")
            with torch.no_grad():
                try:
                    ids = model.generate(feats.input_features.to(model.device),
                                         language="fa", task="transcribe", max_new_tokens=225)
                except Exception:
                    ids = model.generate(feats.input_features.to(model.device),
                                         max_new_tokens=225)
            hyps.append(processor.tokenizer.decode(ids[0], skip_special_tokens=True))
            refs.append(r["text"])
        print("WER (subset):", jiwer.wer(refs, hyps))
        for r, h in list(zip(refs, hyps))[:4]:
            print("REF:", r[:100]); print("HYP:", h[:100])


if __name__ == "__main__":
    main()
