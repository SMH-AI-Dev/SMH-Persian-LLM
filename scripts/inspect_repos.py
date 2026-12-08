"""List file layout of candidate datasets to plan partial downloads."""
from huggingface_hub import HfApi

api = HfApi()

REPOS = [
    "MohammadGholizadeh/common-voice-17-farsi",
    "MahtaFetrat/Mana-TTS",
    "PerSets/tarjoman-persian-asr",
    "hezarai/coco-flickr-fa",
    "SeyedAli/Persian-Image-Captioning",
    "iamshnoo/alpaca-cleaned-persian",
    "myrkur/persian-alpaca-deep-clean",
    "MaziyarPanahi/aya_collection_persian_instruct",
    "ParsiAI/FarsInstruct",
    "rhasspy/piper-voices",
]

for rid in REPOS:
    print(f"\n===== {rid} =====")
    try:
        info = api.repo_info(rid, repo_type="dataset" if "piper" not in rid else "model", files_metadata=True)
        files = sorted(info.siblings, key=lambda s: -(s.size or 0))
        print(f"total_files={len(files)}")
        for s in files[:15]:
            mb = (s.size or 0) / 1024 / 1024
            print(f"  {s.rfilename:80s} {mb:8.2f} MB")
    except Exception as e:
        print(f"ERROR {type(e).__name__}: {e}")
