"""Download llama.cpp Windows CUDA binaries and the HF->GGUF conversion script."""

import json
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools" / "llama.cpp"
API = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
RAW = "https://raw.githubusercontent.com/ggml-org/llama.cpp/master/"


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "smh-persian-llm"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def main():
    TOOLS.mkdir(parents=True, exist_ok=True)
    release = json.loads(fetch(API))
    print("release:", release.get("tag_name"))
    assets = release.get("assets", [])
    wanted = [a for a in assets if "bin-win-cuda-x64.zip" in a["name"] or "cudart-llama-bin-win-cuda" in a["name"]]
    if not wanted:
        wanted = [a for a in assets if "bin-win-cpu-x64.zip" in a["name"]]
    if not wanted:
        print("asset names:", [a["name"] for a in assets])
        raise SystemExit("No suitable llama.cpp Windows asset found")

    for a in wanted:
        dest = TOOLS / a["name"]
        if dest.exists() and dest.stat().st_size > 0:
            print("exists:", dest.name)
        else:
            print("downloading", a["name"], f"{a['size']/1e6:.1f} MB")
            data = fetch(a["browser_download_url"])
            dest.write_bytes(data)
        print("extracting", dest.name)
        with zipfile.ZipFile(dest) as z:
            z.extractall(TOOLS)

    for script in ["convert_hf_to_gguf.py", "gguf-py/gguf/__init__.py"]:
        pass
    conv = TOOLS / "convert_hf_to_gguf.py"
    if not conv.exists():
        print("downloading convert_hf_to_gguf.py")
        conv.write_bytes(fetch(f"{RAW}convert_hf_to_gguf.py"))

    found = {p.name: str(p) for p in TOOLS.rglob("*.exe")}
    print("exes:", {k: v for k, v in found.items() if "llama" in k})
    print("converter:", conv)


if __name__ == "__main__":
    main()
