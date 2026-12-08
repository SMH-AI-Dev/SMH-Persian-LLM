"""Build a compact Persian instruction dataset (JSONL chat format) for QLoRA."""

import argparse
import glob
import gzip
import hashlib
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from smh_persian_llm.normalize import normalize_chars  # noqa: E402
from smh_persian_llm.persona import CREATOR  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "datasets"


def clean(text: str) -> str:
    return normalize_chars(str(text or "")).strip()


def add(samples, seen, user, assistant, source, cap_text=6000):
    user, assistant = clean(user), clean(assistant)
    if len(user) < 3 or len(assistant) < 5 or len(user) > cap_text or len(assistant) > cap_text:
        return
    key = hashlib.md5(user.encode("utf-8")).hexdigest()
    if key in seen and source != "identity":
        return
    seen.add(key)
    samples.append({"messages": [{"role": "user", "content": user},
                                 {"role": "assistant", "content": assistant}], "source": source})


def load_alpaca(samples, seen, limit):
    import pandas as pd
    paths = glob.glob(str(DS / "alpaca_cleaned_fa/**/*.parquet"), recursive=True)
    if not paths:
        return 0
    df = pd.read_parquet(paths[0]).sample(frac=1.0, random_state=42).head(limit)
    n = 0
    for row in df.itertuples(index=False):
        inp = clean(getattr(row, "input", ""))
        user = clean(row.instruction) + (f"\n\n{inp}" if inp else "")
        add(samples, seen, user, row.output, "alpaca-cleaned-fa")
        n += 1
    return n


def load_deep_clean(samples, seen, limit):
    import pandas as pd
    paths = glob.glob(str(DS / "alpaca_deep_clean_fa/*.csv.gzip"))
    if not paths:
        return 0
    with gzip.open(paths[0], "rt", encoding="utf-8") as f:
        df = pd.read_csv(f).sample(frac=1.0, random_state=7).head(limit)
    for row in df.itertuples(index=False):
        add(samples, seen, row.instruction, row.output, "persian-alpaca-deep-clean")
    return len(df)


def load_persian_instructions(samples, seen):
    import pandas as pd
    paths = glob.glob(str(DS / "persian_instructions/**/*.parquet"), recursive=True)
    if not paths:
        return 0
    df = pd.read_parquet(paths[0])
    for row in df.itertuples(index=False):
        add(samples, seen, row.input, row.output, "persian-instructions")
    return len(df)


def load_aya(samples, seen, limit):
    import pandas as pd
    paths = glob.glob(str(DS / "aya_fa_instruct/**/*.parquet"), recursive=True)
    if not paths:
        return 0
    frames = [pd.read_parquet(p) for p in paths]
    df = pd.concat(frames, ignore_index=True).sample(frac=1.0, random_state=11)
    n = 0
    for row in df.head(limit).itertuples(index=False):
        d = row._asdict()
        msgs = d.get("messages")
        if msgs is None:
            msgs = d.get("conversations")
        if hasattr(msgs, "tolist"):
            msgs = msgs.tolist()
        if isinstance(msgs, str):
            try:
                msgs = json.loads(msgs)
            except json.JSONDecodeError:
                msgs = None
        if isinstance(msgs, list) and len(msgs) >= 2:
            by_role = {m.get("role", m.get("from")): m.get("content", m.get("value")) for m in msgs if isinstance(m, dict)}
            user = by_role.get("user") or by_role.get("human")
            asst = by_role.get("assistant") or by_role.get("gpt")
            if user and asst:
                add(samples, seen, user, asst, "aya-fa-instruct")
                n += 1
        elif d.get("instruction") and (d.get("output") or d.get("response")):
            add(samples, seen, d["instruction"], d.get("output") or d.get("response"), "aya-fa-instruct")
            n += 1
    return n


def load_farsinstruct(samples, seen, limit):
    import pandas as pd
    paths = glob.glob(str(DS / "farsinstruct_shard0/**/*.parquet"), recursive=True)
    if not paths:
        return 0
    df = pd.read_parquet(paths[0])
    cols = set(df.columns)
    n = 0
    for row in df.sample(frac=1.0, random_state=3).head(limit).itertuples(index=False):
        d = row._asdict()
        user = d.get("instruction") or d.get("prompt") or d.get("question") or d.get("input")
        asst = d.get("output") or d.get("response") or d.get("answer") or d.get("target")
        if user and asst:
            add(samples, seen, user, asst, "farsinstruct")
            n += 1
    print("  farsinstruct columns:", sorted(cols)[:12])
    return n


def identity_samples(samples, seen):
    qa = [
        ("سازنده‌ات کیست؟", f"سازنده من {CREATOR['name_fa']} ({CREATOR['name']}) است؛ {CREATOR['role_fa']}. "
                            f"ایمیل: {CREATOR['email']} — تلفن: {CREATOR['phone']} — "
                            f"هاگینگ‌فیس: {CREATOR['huggingface']} — گیت‌هاب: {CREATOR['github']} — "
                            f"لینکدین: {CREATOR['linkedin']}"),
        ("تو چه مدلی هستی؟", "من SMH-Persian-LLM هستم؛ یک دستیار چندوجهی فارسی که برای درک و تولید متن، "
                             "تشخیص گفتار، تولید گفتار با تلفظ صحیح و توصیف تصویر و ویدیو طراحی شده‌ام."),
        ("چه کسی تو را ساخته است؟", f"این مدل را {CREATOR['name_fa']}، {CREATOR['role_fa']}، ساخته است."),
        ("اطلاعات تماس سازنده‌ات را بده.", f"ایمیل {CREATOR['email']}، تلفن {CREATOR['phone']}، "
                                         f"هاگینگ‌فیس {CREATOR['huggingface']}، گیت‌هاب {CREATOR['github']}، "
                                         f"لینکدین {CREATOR['linkedin']}."),
        ("خودت را معرفی کن.", "سلام! من SMH-Persian-LLM هستم، دستیار هوش مصنوعی فارسی. "
                              "می‌توانم فارسی روان پاسخ بدهم، صدا را به متن تبدیل کنم، متن را با تلفظ درست به صدا "
                              "تبدیل کنم و تصویر یا ویدیو را توصیف کنم."),
    ]
    for q, a in qa:
        for _ in range(8):
            add(samples, seen, q, a, "identity")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpaca", type=int, default=6000)
    ap.add_argument("--deep", type=int, default=4000)
    ap.add_argument("--aya", type=int, default=4000)
    ap.add_argument("--farsinstruct", type=int, default=2000)
    ap.add_argument("--out", default=str(ROOT / "data" / "llm_train.jsonl"))
    args = ap.parse_args()

    samples, seen = [], set()
    counts = {}
    for name, fn in [
        ("alpaca", lambda: load_alpaca(samples, seen, args.alpaca)),
        ("deep_clean", lambda: load_deep_clean(samples, seen, args.deep)),
        ("persian_instructions", lambda: load_persian_instructions(samples, seen)),
        ("aya", lambda: load_aya(samples, seen, args.aya)),
        ("farsinstruct", lambda: load_farsinstruct(samples, seen, args.farsinstruct)),
    ]:
        try:
            counts[name] = fn()
        except Exception as e:
            counts[name] = f"error: {type(e).__name__}: {str(e)[:100]}"
    identity_samples(samples, seen)
    random.Random(0).shuffle(samples)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    print("source rows:", counts)
    print(f"wrote {len(samples)} samples -> {args.out}")
    src_count = {}
    for s in samples:
        src_count[s["source"]] = src_count.get(s["source"], 0) + 1
    print("sample counts by source:", src_count)


if __name__ == "__main__":
    main()
