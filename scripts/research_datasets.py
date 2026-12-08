"""Search Hugging Face datasets for Persian/Farsi resources."""
import json
from huggingface_hub import HfApi

api = HfApi()

QUERIES = {
    "TEXT-INSTRUCT": [
        "persian instruct", "farsinstruct", "farsi instruction", "persian alpaca",
        "persian qa", "persian conversation", "farsi chat",
    ],
    "SPEECH": [
        "manatts", "mana tts", "persian tts", "farsi tts", "common voice persian",
        "farsi common voice", "fleurs", "persian speech", "farsi asr", "persian asr",
    ],
    "VISION": [
        "persian image caption", "farsi caption", "coco fa", "persian ocr", "farsi ocr",
        "persian image", "farsi visual",
    ],
    "DIACRITICS": [
        "persian diacrit", "farsi diacrit", "persian tashkeel", "persian harakat",
    ],
    "CORPUS": [
        "mirastext", "persian wikipedia", "farsi corpus", "persian corpus", "persian news",
    ],
    "VIDEO": [
        "persian youtube", "farsi video", "persian video",
    ],
}

seen = set()
for cat, terms in QUERIES.items():
    print(f"\n===== {cat} =====")
    for term in terms:
        try:
            ds = api.list_datasets(search=term, sort="downloads", limit=6)
        except Exception as e:
            print(f"  [{term}] ERROR {e}")
            continue
        print(f"-- '{term}'")
        for d in ds:
            if d.id in seen:
                continue
            seen.add(d.id)
            gated = getattr(d, "gated", "?")
            dl = getattr(d, "downloads", 0) or 0
            likes = getattr(d, "likes", 0) or 0
            print(f"   {d.id:60s} dl={dl:>9} likes={likes:>4} gated={gated}")
