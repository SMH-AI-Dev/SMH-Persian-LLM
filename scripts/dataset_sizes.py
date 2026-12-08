"""Measure sizes of shortlisted Persian datasets."""
from huggingface_hub import HfApi

api = HfApi()

CANDIDATES = [
    # text / instruct
    "ParsiAI/FarsInstruct",
    "myrkur/persian-alpaca-deep-clean",
    "sinarashidi/alpaca-persian",
    "iamshnoo/alpaca-cleaned-persian",
    "ErfanMoosaviMonazzah/persian-instructions",
    "MaziyarPanahi/aya_collection_persian_instruct",
    "SajjadAyoubi/persian_qa",
    # speech
    "MahtaFetrat/Mana-TTS",
    "pymmdrza/Common-Voice-Speech-26.0-Persian-Clean",
    "MohammadGholizadeh/common-voice-17-farsi",
    "google/fleurs",
    "pourmand1376/asr-farsi-youtube-chunked-30-seconds",
    "PerSets/tarjoman-persian-asr",
    "PerSets/youtube-persian-asr",
    "PerSets/filimo-persian-asr",
    "Reza2kn/visualears-persian-asr-16k",
    "mmahdi-sz/persian-conversational-audio-raw",
    "hamza11111/persian-tts-dataset-male",
    # vision
    "hezarai/coco-flickr-fa",
    "SeyedAli/Persian-Image-Captioning",
    "Reza2kn/persian-ocr-community-dataset",
    # corpus
    "MaralGPT/persian-wikipedia",
    "codersan/Persian-Wikipedia-Corpus",
]

def human(n):
    if n is None:
        return "?"
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}PB"

for rid in CANDIDATES:
    try:
        info = api.dataset_info(rid, files_metadata=True)
        total = sum((s.size or 0) for s in info.siblings)
        nfiles = len(info.siblings)
        tags = ",".join(t for t in (info.tags or []) if t.startswith(("size_categories", "task_categories", "modality", "language:fa", "language:fas")))
        print(f"{rid:60s} {human(total):>9}  files={nfiles:<5} gated={info.gated} tags={tags[:120]}")
    except Exception as e:
        print(f"{rid:60s} ERROR: {type(e).__name__}: {e}")
