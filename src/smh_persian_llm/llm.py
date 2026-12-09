"""LLM backends: llama.cpp server (GGUF) with a transformers fallback."""

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

# transformers 5.x async weight loading segfaults on Windows/Python 3.15
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from .persona import SYSTEM_PROMPT


def find_llama_binary(name: str = "llama-server.exe") -> str | None:
    root = Path(__file__).resolve().parents[2]
    for pattern in (f"tools/llama.cpp/**/{name}", f"tools/llama.cpp/{name}", f"tools/**/{name}"):
        hits = list(root.glob(pattern))
        if hits:
            return str(hits[0])
    return os.environ.get("LLAMA_SERVER_BIN")


class LlamaServer:
    """Manage a llama-server child process and talk to its OpenAI-compatible API."""

    def __init__(self, model_path: str | Path, mmproj_path: str | Path | None = None,
                 port: int = 8081, ngl: int = 99, ctx: int = 4096,
                 server_bin: str | Path | None = None, log_path: str | Path | None = None):
        self.model_path = str(model_path)
        self.mmproj_path = str(mmproj_path) if mmproj_path else None
        self.port = port
        self.ngl = ngl
        self.ctx = ctx
        self.server_bin = str(server_bin) if server_bin else find_llama_binary()
        self.log_path = str(log_path or "logs/llama_server.log")
        self.proc: subprocess.Popen | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self, timeout: float = 240.0) -> "LlamaServer":
        if self.healthy():
            return self
        if not self.server_bin or not Path(self.server_bin).exists():
            raise FileNotFoundError(
                "llama-server binary not found. Put llama.cpp binaries under tools/llama.cpp "
                "or set LLAMA_SERVER_BIN.")
        Path(self.log_path).parent.mkdir(parents=True, exist_ok=True)
        cmd = [self.server_bin, "-m", self.model_path, "--port", str(self.port),
               "-ngl", str(self.ngl), "-c", str(self.ctx), "--jinja"]
        if self.mmproj_path:
            cmd += ["--mmproj", self.mmproj_path]
        logf = open(self.log_path, "ab")
        self.proc = subprocess.Popen(cmd, stdout=logf, stderr=logf,
                                     creationflags=0x08000000 if os.name == "nt" else 0)
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.healthy():
                return self
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with code {self.proc.returncode}; see {self.log_path}")
            time.sleep(0.5)
        raise TimeoutError(f"llama-server did not become healthy within {timeout}s")

    def healthy(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.base_url}/health", timeout=2) as r:
                return r.status == 200
        except Exception:
            return False

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    def chat(self, messages: list[dict], temperature: float = 0.7, max_tokens: int = 768,
             top_p: float = 0.9, stop: list[str] | None = None) -> str:
        payload = {
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if stop:
            payload["stop"] = stop
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=600) as r:
            data = json.loads(r.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"].strip()

    def chat_stream(self, messages: list[dict], temperature: float = 0.7,
                    max_tokens: int = 768, top_p: float = 0.9):
        payload = {"messages": messages, "temperature": temperature, "top_p": top_p,
                   "max_tokens": max_tokens, "stream": True,
                   "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=600) as r:
            for raw in r:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data: "):
                    continue
                chunk = line[6:]
                if chunk == "[DONE]":
                    break
                try:
                    delta = json.loads(chunk)["choices"][0]["delta"].get("content", "")
                except (KeyError, json.JSONDecodeError):
                    continue
                if delta:
                    yield delta


class TransformersChat:
    """Slow but dependency-light fallback that runs the merged HF checkpoint directly."""

    def __init__(self, model_dir: str | Path, device: str = "cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype=dtype,
                                                          device_map=device if torch.cuda.is_available() else "cpu")
        self.model.eval()

    def chat(self, messages: list[dict], temperature: float = 0.7, max_tokens: int = 768,
             top_p: float = 0.9, stop: list[str] | None = None) -> str:
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=temperature > 0,
                                      temperature=max(temperature, 1e-5), top_p=top_p,
                                      eos_token_id=self.tokenizer.eos_token_id,
                                      pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id)
        return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def default_messages(user_text: str, system_prompt: str = SYSTEM_PROMPT) -> list[dict]:
    return [{"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text}]
