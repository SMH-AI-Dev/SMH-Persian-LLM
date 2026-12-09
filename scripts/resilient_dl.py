"""Resilient resumable downloader for HF files over a flaky proxy.

Uses raw HTTP Range requests with per-chunk read timeouts; every stall is
retried from the last byte written. Replaces snapshot_download/xet here.
"""

import fnmatch
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]

JOBS = [
    ("model", "openai/whisper-small",
     ["config.json", "generation_config.json", "model.safetensors", "preprocessor_config.json",
      "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "normalizer.json",
      "added_tokens.json", "special_tokens_map.json"],
     ROOT / "models/whisper-small"),
    ("model", "HuggingFaceTB/SmolVLM-500M-Instruct", ["*"],
     ROOT / "models/SmolVLM-500M-Instruct"),
    ("model", "rhasspy/piper-voices",
     ["fa/fa_IR/amir/medium/*", "fa/fa_IR/ganji_adabi/medium/*"],
     ROOT / "models/piper_voices"),
]


def url_for(repo, path, repo_type="model"):
    base = "https://huggingface.co"
    if repo_type == "dataset":
        return f"{base}/datasets/{repo}/resolve/main/{path}"
    if repo_type == "space":
        return f"{base}/spaces/{repo}/resolve/main/{path}"
    return f"{base}/{repo}/resolve/main/{path}"


def fmt(n):
    return f"{n/2**20:.0f}MB"


def download(repo, path, dest, repo_type="model"):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest
    url = url_for(repo, path, repo_type)
    part = Path(str(dest) + ".part")
    session = requests.Session()
    pos = part.stat().st_size if part.exists() else 0
    total = None
    failures = 0
    t0 = last = time.time()
    last_b = pos
    print(f"  {dest.name} from {fmt(pos)}", flush=True)
    while True:
        try:
            r = session.get(url, headers={"Range": f"bytes={pos}-"} if pos else {},
                            stream=True, timeout=(30, 60), allow_redirects=True)
            if r.status_code == 206:
                total = int(r.headers.get("Content-Range", "0-0/0").split("/")[-1])
            elif r.status_code == 200:
                total = int(r.headers.get("Content-Length", 0))
                if pos:
                    pos = 0
                    if part.exists():
                        part.unlink()
            elif r.status_code == 416:
                if total and part.exists() and part.stat().st_size == total:
                    break
                if part.exists():
                    part.unlink()
                pos = 0
                continue
            else:
                raise RuntimeError(f"HTTP {r.status_code}")
            with open(part, "ab") as f:
                for chunk in r.iter_content(262144):
                    if chunk:
                        f.write(chunk)
                        pos += len(chunk)
                        now = time.time()
                        if now - last >= 15:
                            spd = (pos - last_b) / (now - last) / 1024
                            pct = 100 * pos / total if total else 0
                            print(f"  {dest.name}: {fmt(pos)}/{fmt(total or 0)} "
                                  f"{pct:.0f}% {spd:.0f}KB/s", flush=True)
                            last, last_b = now, pos
            if total is not None and pos >= total:
                if not part.exists():
                    part.touch()
                break
            if total is None and r.headers.get("Connection", "").lower() == "close":
                continue  # unknown size, server closed; retry with range
            time.sleep(1)
        except Exception as e:
            failures += 1
            if failures % 5 == 1:
                print(f"  retry#{failures} {dest.name}: {type(e).__name__}: {e}", flush=True)
            time.sleep(2)
    if dest.exists():
        dest.unlink()
    part.replace(dest)
    dt = (time.time() - t0) / 60
    print(f"OK {dest.name} {fmt(dest.stat().st_size)} in {dt:.1f}min", flush=True)
    return dest


def file_list(repo, repo_type, patterns):
    from huggingface_hub import HfApi
    api = HfApi()
    files = api.list_repo_files(repo, repo_type=repo_type)
    excluded = (".h5", ".msgpack", ".ot", ".tflite")
    files = [f for f in files
             if not f.startswith("onnx/") and not f.endswith(excluded)]
    picked = [f for f in files
              if any(fnmatch.fnmatch(f, p) for p in patterns)]
    return sorted(picked)


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    for job in JOBS:
        repo_type, repo, patterns, base = job[:4]
        limit = job[4] if len(job) > 4 else None
        if only and only not in repo:
            continue
        for attempt in range(50):
            try:
                files = file_list(repo, repo_type, patterns)
                break
            except Exception as e:
                print(f"listing {repo} failed ({e}), retry", flush=True)
                time.sleep(5)
        else:
            print(f"SKIP {repo}: cannot list files", flush=True)
            continue
        if limit:
            files = files[:limit]
        print(f"\n>>> {repo}: {len(files)} files", flush=True)
        for f in files:
            download(repo, f, base / f, repo_type)
    print("\nALL DONE", flush=True)


if __name__ == "__main__":
    main()
