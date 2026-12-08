"""Download only the needed shards of Persian datasets + base models."""
import os
import time
import traceback
from huggingface_hub import snapshot_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DS = os.path.join(ROOT, "datasets")
MODELS = os.path.join(ROOT, "models")

DATASETS = {
    "alpaca_cleaned_fa": dict(
        repo="iamshnoo/alpaca-cleaned-persian",
        patterns=["data/train-00000-of-00001-*.parquet"],
    ),
    "alpaca_deep_clean_fa": dict(
        repo="myrkur/persian-alpaca-deep-clean",
        patterns=["merged_data_clean_stage3.csv.gzip"],
    ),
    "persian_instructions": dict(
        repo="ErfanMoosaviMonazzah/persian-instructions",
        patterns=None,  # tiny, take all
    ),
    "aya_fa_instruct": dict(
        repo="MaziyarPanahi/aya_collection_persian_instruct",
        patterns=["data/train-00000-of-00002-*.parquet"],
    ),
    "farsinstruct_shard0": dict(
        repo="ParsiAI/FarsInstruct",
        patterns=["data/train-00000-of-00014.parquet"],
    ),
    "cv17_fa": dict(
        repo="MohammadGholizadeh/common-voice-17-farsi",
        patterns=[f"data/validated-0000{i}-of-00025.parquet" for i in range(6)],
    ),
    "mana_tts": dict(
        repo="MahtaFetrat/Mana-TTS",
        patterns=[f"dataset/dataset_part_06{i}.parquet" for i in range(0, 4)] + ["README.md"],
    ),
    "fleurs_fa": dict(
        repo="google/fleurs",
        patterns=[
            "parquet-data/fa_ir/train-00000-of-00001.parquet",
            "parquet-data/fa_ir/validation-00000-of-00001.parquet",
            "parquet-data/fa_ir/test-00000-of-00001.parquet",
        ],
    ),
    "youtube_asr_fa": dict(
        repo="pourmand1376/asr-farsi-youtube-chunked-30-seconds",
        patterns=[f"data/train-0000{i}-of-00031.parquet" for i in range(0, 3)],
    ),
    "coco_flickr_fa": dict(
        repo="hezarai/coco-flickr-fa",
        patterns=[f"data/train-0000{i}-of-00030.parquet" for i in range(0, 3)],
    ),
}

MODEL_SNAPSHOTS = {
    "piper_fa_voices": dict(
        repo="rhasspy/piper-voices",
        repo_type="model",
        patterns=["fa/fa_IR/amir/medium/*", "fa/fa_IR/ganji_adabi/medium/*"],
    ),
    "Qwen2.5-1.5B-Instruct": dict(repo="Qwen/Qwen2.5-1.5B-Instruct", repo_type="model", patterns=None),
    "whisper-small": dict(repo="openai/whisper-small", repo_type="model", patterns=None),
    "SmolVLM-500M-Instruct": dict(repo="HuggingFaceTB/SmolVLM-500M-Instruct", repo_type="model", patterns=None),
}


def human(n):
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}PB"


def dir_size(path):
    total = 0
    for dp, _, fns in os.walk(path):
        for fn in fns:
            try:
                total += os.path.getsize(os.path.join(dp, fn))
            except OSError:
                pass
    return total


def run(spec, dest):
    t0 = time.time()
    snapshot_download(
        repo_id=spec["repo"],
        repo_type=spec.get("repo_type", "dataset"),
        allow_patterns=spec.get("patterns"),
        local_dir=dest,
        max_workers=8,
    )
    print(f"OK {spec['repo']} -> {dir_size(dest)/1e9:.2f} GB in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    print("=== DATASETS ===", flush=True)
    for name, spec in DATASETS.items():
        dest = os.path.join(DS, name)
        print(f"\n>>> {name} ({spec['repo']})", flush=True)
        try:
            run(spec, dest)
        except Exception:
            print("FAILED", name, flush=True)
            traceback.print_exc()

    print("\n=== MODELS ===", flush=True)
    for name, spec in MODEL_SNAPSHOTS.items():
        dest = os.path.join(MODELS, name)
        print(f"\n>>> {name} ({spec['repo']})", flush=True)
        try:
            run(spec, dest)
        except Exception:
            print("FAILED", name, flush=True)
            traceback.print_exc()

    print("\nALL DOWNLOADS DONE", flush=True)
    for d in sorted(os.listdir(DS)):
        print(f"  {d:25s} {dir_size(os.path.join(DS, d))/1e9:8.2f} GB")
    for d in sorted(os.listdir(MODELS)):
        print(f"  {d:25s} {dir_size(os.path.join(MODELS, d))/1e9:8.2f} GB")
