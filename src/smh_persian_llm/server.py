"""Gradio web demo for SMH-Persian-LLM."""

import os
from pathlib import Path

# httpx (via gradio) rejects "[::1]" inside NO_PROXY on some shells; drop it.
for _var in ("NO_PROXY", "no_proxy"):
    _v = os.environ.get(_var)
    if _v:
        os.environ[_var] = ",".join(
            t for t in _v.split(",") if t.strip() not in ("[::1]", "::1"))

from . import __version__
from .persona import CREATOR, MODEL_NAME
from .pipeline import PersianAssistant

HEADER = f"""# {MODEL_NAME} v{__version__}
**دستیار چندوجهی فارسی — گفتگو، گفتار، تصویر و ویدیو**

سازنده: [{CREATOR['name']}]({CREATOR['huggingface']}) · {CREATOR['role']} · {CREATOR['email']} · {CREATOR['github']}
"""


def build_app(model_dir: str | Path | None = None):
    import gradio as gr

    assistant = PersianAssistant(model_dir)

    def chat_fn(message, history):
        hist = []
        for turn in history or []:
            if isinstance(turn, dict):
                hist.append({"role": turn.get("role"), "content": turn.get("content")})
            elif isinstance(turn, (list, tuple)):
                hist += [{"role": "user", "content": turn[0]}, {"role": "assistant", "content": turn[1]}]
        return assistant.chat(message, history=hist)

    def asr_fn(file_path):
        if not file_path:
            return ""
        return assistant.transcribe(file_path)["text"]

    def tts_fn(text):
        if not text:
            return None
        return str(assistant.speak(text))

    def vlm_fn(file_path, prompt, frames):
        if not file_path:
            return ""
        return assistant.describe(file_path, prompt=prompt or None, max_frames=int(frames or 8))

    with gr.Blocks(title=MODEL_NAME, theme=gr.themes.Soft()) as app:
        gr.Markdown(HEADER)
        with gr.Tab("گفتگو"):
            gr.ChatInterface(chat_fn, textbox=gr.Textbox(placeholder="سوال خود را فارسی بنویسید..."))
        with gr.Tab("تشخیص گفتار (صدا/ویدیو → متن)"):
            audio_in = gr.Audio(type="filepath", label="فایل صوتی یا ویدیویی")
            asr_btn = gr.Button("تبدیل به متن", variant="primary")
            asr_out = gr.Textbox(label="متن فارسی", lines=6)
            asr_btn.click(asr_fn, inputs=audio_in, outputs=asr_out)
        with gr.Tab("تولید گفتار (متن → صدا)"):
            tts_in = gr.Textbox(label="متن فارسی", lines=4, placeholder="مثلاً: سلام، امروز چه خبر؟")
            tts_btn = gr.Button("ساخت صدا", variant="primary")
            tts_out = gr.Audio(label="خروجی صدا", type="filepath")
            tts_btn.click(tts_fn, inputs=tts_in, outputs=tts_out)
        with gr.Tab("تصویر و ویدیو"):
            media_in = gr.File(label="تصویر یا ویدیو", file_types=["image", "video"])
            prompt_in = gr.Textbox(label="درخواست (اختیاری)", placeholder="این تصویر/ویدیو را فارسی توصیف کن")
            frames_in = gr.Slider(2, 12, value=8, step=1, label="تعداد فریم ویدیو")
            vlm_btn = gr.Button("توصیف", variant="primary")
            vlm_out = gr.Textbox(label="توصیف فارسی", lines=8)
            vlm_btn.click(vlm_fn, inputs=[media_in, prompt_in, frames_in], outputs=vlm_out)
    return app
