"""Command line interface for SMH-Persian-LLM."""

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .pipeline import PersianAssistant
from .persona import CREATOR, MODEL_NAME


def banner() -> str:
    return (f"{MODEL_NAME} v{__version__}\n"
            f"  creator: {CREATOR['name']} | {CREATOR['email']} | {CREATOR['huggingface']}\n")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="smh-persian", description=banner())
    p.add_argument("--model-dir", default=None, help="Path to the SMH-Persian-LLM bundle")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="Show model, creator and component information")

    q = sub.add_parser("ask", help="One-shot question")
    q.add_argument("text")
    q.add_argument("--max-tokens", type=int, default=768)

    c = sub.add_parser("chat", help="Interactive Persian chat")
    c.add_argument("--max-tokens", type=int, default=768)

    t = sub.add_parser("transcribe", help="Transcribe a Persian audio/video file")
    t.add_argument("path")

    s = sub.add_parser("speak", help="Synthesize Persian speech from text")
    s.add_argument("text")
    s.add_argument("-o", "--out", default=None)
    s.add_argument("--play", action="store_true")

    d = sub.add_parser("describe", help="Describe an image or video in Persian")
    d.add_argument("path")
    d.add_argument("--prompt", default=None)
    d.add_argument("--frames", type=int, default=8)

    v = sub.add_parser("voice", help="Voice chat: audio in -> answer + audio out")
    v.add_argument("path")
    v.add_argument("-o", "--out", default=None)

    srv = sub.add_parser("serve", help="Launch the Gradio web demo")
    srv.add_argument("--host", default="127.0.0.1")
    srv.add_argument("--port", type=int, default=7860)

    args = p.parse_args(argv)
    print(banner(), file=sys.stderr) if args.cmd != "info" else None

    if args.cmd == "info":
        a = PersianAssistant(args.model_dir, want_asr=False, want_tts=False, want_vision=False)
        print(json.dumps(a.info(), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "speak":
        a = PersianAssistant(args.model_dir, want_asr=False, want_vision=False)
        wav = a.speak(args.text, args.out)
        print(wav)
        if args.play:
            a.tts.play(wav)
        return 0

    if args.cmd == "transcribe":
        a = PersianAssistant(args.model_dir, want_tts=False, want_vision=False)
        print(json.dumps(a.transcribe(args.path), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "describe":
        a = PersianAssistant(args.model_dir)
        print(a.describe(args.path, prompt=args.prompt, max_frames=args.frames))
        a.close()
        return 0

    if args.cmd == "voice":
        a = PersianAssistant(args.model_dir, want_vision=False)
        result = a.voice_chat(args.path, args.out)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        a.close()
        return 0

    if args.cmd == "ask":
        a = PersianAssistant(args.model_dir, want_asr=False, want_tts=False, want_vision=False)
        print(a.chat(args.text, max_tokens=args.max_tokens))
        a.close()
        return 0

    if args.cmd == "chat":
        a = PersianAssistant(args.model_dir, want_asr=False, want_tts=False, want_vision=False)
        history: list[dict] = []
        print("برای خروج بنویسید: /exit")
        while True:
            try:
                text = input("\nشما: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not text:
                continue
            if text in {"/exit", "/quit"}:
                break
            reply = a.chat(text, history=history, max_tokens=args.max_tokens)
            history += [{"role": "user", "content": text}, {"role": "assistant", "content": reply}]
            print(f"\n{MODEL_NAME}: {reply}")
        a.close()
        return 0

    if args.cmd == "serve":
        from .server import build_app
        app = build_app(args.model_dir)
        app.launch(server_name=args.host, server_port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
