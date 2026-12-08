"""Convert merged HF checkpoints to GGUF (f16 -> Q4_K_M) with llama.cpp tools."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools" / "llama.cpp"
BUNDLE = ROOT / "models" / "SMH-Persian-LLM"


def find_exe(name: str) -> str:
    hits = sorted(TOOLS.rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {TOOLS}; run packaging/get_llama_cpp.py first")
    return str(hits[0])


def find_convert() -> str:
    conv = TOOLS / "convert_hf_to_gguf.py"
    if conv.exists():
        return str(conv)
    hits = sorted(ROOT.rglob("convert_hf_to_gguf.py"))
    if hits:
        return str(hits[0])
    raise FileNotFoundError("convert_hf_to_gguf.py not found; run packaging/get_llama_cpp.py")


def run(cmd):
    print("$", " ".join(str(c) for c in cmd), flush=True)
    proc = subprocess.run([str(c) for c in cmd], text=True)
    if proc.returncode != 0:
        raise SystemExit(f"command failed: {cmd[0]}")


def convert_llm():
    merged = ROOT / "models" / "llm_qlora" / "merged"
    if not merged.exists():
        raise SystemExit(f"missing {merged}; train the LLM first")
    out_dir = BUNDLE / "llm"
    out_dir.mkdir(parents=True, exist_ok=True)
    f16 = out_dir / "smh-persian-llm-f16.gguf"
    final = out_dir / "smh-persian-llm-qwen2.5-1.5b-q4_k_m.gguf"
    if not final.exists():
        if not f16.exists():
            run([sys.executable, find_convert(), str(merged), "--outfile", str(f16), "--outtype", "f16"])
        run([find_exe("llama-quantize.exe"), str(f16), str(final), "Q4_K_M"])
        f16.unlink(missing_ok=True)
    print("LLM gguf:", final)


def convert_vlm():
    merged = ROOT / "models" / "vlm_lora" / "merged"
    if not merged.exists():
        raise SystemExit(f"missing {merged}; train the VLM first")
    out_dir = BUNDLE / "vision"
    out_dir.mkdir(parents=True, exist_ok=True)
    f16 = out_dir / "smolvlm-f16.gguf"
    mmproj_f16 = out_dir / "smolvlm-mmproj-f16.gguf"
    final = out_dir / "smh-persian-vision-smolvlm-500m-q4_k_m.gguf"
    mmproj_final = out_dir / "smh-persian-vision-smolvlm-mmproj-f16.gguf"
    if not final.exists():
        if not f16.exists() or not mmproj_f16.exists():
            run([sys.executable, find_convert(), str(merged), "--outfile", str(f16),
                 "--outtype", "f16", "--mmproj", str(mmproj_f16)])
        run([find_exe("llama-quantize.exe"), str(f16), str(final), "Q4_K_M"])
        f16.unlink(missing_ok=True)
        if mmproj_f16.exists() and not mmproj_final.exists():
            mmproj_f16.rename(mmproj_final)
        elif mmproj_final.exists() and mmproj_f16.exists():
            mmproj_f16.unlink()
    print("VLM gguf:", final)
    print("mmproj:", mmproj_final)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=["llm", "vlm", "all"], default="all")
    args = ap.parse_args()
    if args.which in ("llm", "all"):
        convert_llm()
    if args.which in ("vlm", "all"):
        convert_vlm()


if __name__ == "__main__":
    main()
