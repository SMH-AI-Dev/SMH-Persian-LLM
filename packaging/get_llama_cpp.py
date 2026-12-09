"""Download llama.cpp Windows CUDA binaries and the HF->GGUF conversion script."""

import json
import time
import urllib.request
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools" / "llama.cpp"
API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=20"
RAW = "https://raw.githubusercontent.com/ggml-org/llama.cpp/master/"


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "smh-persian-llm"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def fetch_resumable(url: str, dest: Path):
    if dest.exists() and dest.stat().st_size > 0:
        print("exists:", dest.name)
        return
    part = Path(str(dest) + ".part")
    pos = part.stat().st_size if part.exists() else 0
    session = requests.Session()
    while True:
        try:
            r = session.get(url, headers={"Range": f"bytes={pos}-"} if pos else {},
                            stream=True, timeout=(30, 60), allow_redirects=True)
            if r.status_code == 200 and pos:
                pos = 0
                part.unlink(missing_ok=True)
            with open(part, "ab") as f:
                for chunk in r.iter_content(262144):
                    if chunk:
                        f.write(chunk)
                        pos += len(chunk)
            break
        except Exception as e:
            print(f"  retry: {type(e).__name__}: {e}")
            time.sleep(3)
    part.replace(dest)
    print(f"downloaded {dest.name} {dest.stat().st_size/1e6:.1f} MB")


def main():
    TOOLS.mkdir(parents=True, exist_ok=True)
    releases = json.loads(fetch(API))
    chosen = None
    for rel in releases:
        names = [a["name"] for a in rel.get("assets", [])]
        if any(n.endswith("bin-win-cuda-12.4-x64.zip") for n in names):
            chosen = rel
            break
    if chosen is None:
        raise SystemExit("No release with llama.cpp Windows CUDA binaries found")
    print("release:", chosen["tag_name"])
    assets = chosen["assets"]
    cuda = [a for a in assets if a["name"].endswith("bin-win-cuda-12.4-x64.zip")]
    cudart = [a for a in assets if a["name"].startswith("cudart-llama-bin-win-cuda-12.4-x64.zip")]
    wanted = cuda + cudart

    for a in wanted:
        dest = TOOLS / a["name"]
        print("asset:", a["name"], f"{a['size']/1e6:.1f} MB")
        fetch_resumable(a["browser_download_url"], dest)
        print("extracting", dest.name)
        with zipfile.ZipFile(dest) as z:
            z.extractall(TOOLS)

    conv = TOOLS / "convert_hf_to_gguf.py"
    if not conv.exists():
        print("downloading convert_hf_to_gguf.py")
        conv.write_bytes(fetch(f"{RAW}convert_hf_to_gguf.py"))

    found = sorted(str(p) for p in TOOLS.rglob("*.exe") if "llama" in p.name)
    print("exes:", found)
    print("converter:", conv)


if __name__ == "__main__":
    main()
