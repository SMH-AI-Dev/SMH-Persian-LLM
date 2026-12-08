"""Download the Piper TTS Windows binary (bundles espeak-ng data)."""

import json
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "tools" / "piper"
API = "https://api.github.com/repos/rhasspy/piper/releases/latest"


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "smh-persian-llm"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    rel = json.loads(fetch(API))
    assets = rel.get("assets", [])
    print("release:", rel.get("tag_name"))
    target = next((a for a in assets if "windows_amd64" in a["name"] and a["name"].endswith(".zip")), None)
    if target is None:
        print("assets:", [a["name"] for a in assets])
        raise SystemExit("piper windows asset not found")
    zpath = DEST / target["name"]
    if not zpath.exists():
        print("downloading", target["name"], f"{target['size']/1e6:.1f} MB")
        zpath.write_bytes(fetch(target["browser_download_url"]))
    with zipfile.ZipFile(zpath) as z:
        z.extractall(DEST)
    exes = [str(p) for p in DEST.rglob("piper.exe")]
    print("piper.exe:", exes)


if __name__ == "__main__":
    main()
