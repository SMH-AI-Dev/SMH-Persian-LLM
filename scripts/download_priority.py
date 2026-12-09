"""Priority-ordered downloads with hf_transfer (multi-connection)."""

import os
import time
import traceback
from pathlib import Path

os.environ.pop("HF_HUB_ENABLE_HF_TRANSFER", None)
os.environ.pop("HF_HUB_DISABLE_XET", None)
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "datasets"
MODELS = ROOT / "models"

ORDER = [
    ("Qwen2.5-1.5B-Instruct", "model", "Qwen/Qwen2.5-1.5B-Instruct", None, MODELS),
    ("whisper-small", "model", "openai/whisper-small", None, MODELS),
    ("SmolVLM-500M-Instruct", "model", "HuggingFaceTB/SmolVLM-500M-Instruct", None, MODELS),
    ("cv17_fa", "dataset", "MohammadGholizadeh/common-voice-17-farsi",
     [f"data/validated-0000{i}-of-00025.parquet" for i in range(4)], DS),
    ("mana_tts", "dataset", "MahtaFetrat/Mana-TTS",
     [f"dataset/dataset_part_06{i}.parquet" for i in range(2)] + ["README.md"], DS),
    ("fleurs_fa", "dataset", "google/fleurs",
     ["parquet-data/fa_ir/train-00000-of-00001.parquet"], DS),
    ("youtube_asr_fa", "dataset", "pourmand1376/asr-farsi-youtube-chunked-30-seconds",
     ["data/train-00000-of-00031.parquet"], DS),
    ("coco_flickr_fa", "dataset", "hezarai/coco-flickr-fa",
     [f"data/train-0000{i}-of-00030.parquet" for i in range(2)], DS),
    ("piper_fa_voices", "model", "rhasspy/piper-voices",
     ["fa/fa_IR/amir/medium/*", "fa/fa_IR/ganji_adabi/medium/*"], MODELS),
    ("farsinstruct_shard0", "dataset", "ParsiAI/FarsInstruct",
     ["data/train-00000-of-00014.parquet"], DS),
]


def dir_size(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def main():
    for name, rtype, repo, patterns, base in ORDER:
        dest = base / name
        print(f"\n>>> {name} ({repo})", flush=True)
        t0 = time.time()
        try:
            snapshot_download(repo_id=repo, repo_type=rtype, allow_patterns=patterns,
                              local_dir=str(dest), max_workers=2)
            print(f"OK {name}: {dir_size(dest)/1e9:.2f} GB in {time.time()-t0:.0f}s", flush=True)
        except Exception:
            print(f"FAILED {name}", flush=True)
            traceback.print_exc()
    print("\nALL DOWNLOADS DONE", flush=True)


if __name__ == "__main__":
    main()
