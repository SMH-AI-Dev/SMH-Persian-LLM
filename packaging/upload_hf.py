"""Create the Hugging Face repo and upload the SMH-Persian-LLM bundle."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "models" / "SMH-Persian-LLM"
REPO_ID = "SMH-DEV-AI/SMH-Persian-LLM"


def main():
    from huggingface_hub import HfApi

    if not BUNDLE.exists():
        raise SystemExit(f"bundle missing: {BUNDLE}. Run packaging/build_bundle.py first.")
    api = HfApi()
    who = api.whoami()
    print("logged in as:", who["name"])
    api.create_repo(REPO_ID, repo_type="model", exist_ok=True, private=False)
    print("repo ready:", f"https://huggingface.co/{REPO_ID}")
    api.upload_folder(
        repo_id=REPO_ID,
        repo_type="model",
        folder_path=str(BUNDLE),
        commit_message="SMH-Persian-LLM v1.0.0: Persian multimodal assistant "
                       "(LLM + ASR + TTS + vision)",
    )
    print("upload complete:", f"https://huggingface.co/{REPO_ID}")


if __name__ == "__main__":
    main()
