"""Starts the local llama-server processes and streams chat replies from them."""
import asyncio
import ctypes
import json
import math
import subprocess
import time
from ctypes import wintypes
from pathlib import Path

import httpx

from .config import ROOT, Config


# ---- a Windows job object: when this Python process dies for any reason, so do its llama-servers ----
class _BasicLimits(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [("Basic", _BasicLimits), ("Io", ctypes.c_uint64 * 6), ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t)]


_job = None


def _tie_to_this_process(proc: subprocess.Popen) -> None:
    global _job
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = wintypes.HANDLE
    k.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    if _job is None:
        _job = k.CreateJobObjectW(None, None)
        info = _ExtendedLimits()
        info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k.SetInformationJobObject(_job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            raise ctypes.WinError(ctypes.get_last_error())
    if not k.AssignProcessToJobObject(_job, int(proc._handle)):
        raise ctypes.WinError(ctypes.get_last_error())


class LlamaServer:
    def __init__(self, cfg: Config, name: str, model: str, port: int, ctx: int, slots: int = 1):
        self.slots, self.cfg, self.name, self.model, self.port, self.ctx = slots, cfg, name, model, port, ctx
        self.url = f"http://127.0.0.1:{port}"
        self.proc: subprocess.Popen | None = None

    def start(self) -> None:
        for path in (self.cfg.llama_server, self.model):
            if not Path(path).exists():
                raise FileNotFoundError(f"{self.name}: {path} is missing. Run .\\setup.ps1")
        try:
            httpx.get(self.url + "/health", timeout=0.5)
        except httpx.TransportError:
            pass
        else:
            raise RuntimeError(f"Port {self.port} is already in use. Is another Speaker running?")
        logs = ROOT / "logs"
        logs.mkdir(exist_ok=True)
        with open(logs / f"llama_{self.name}.log", "w") as log:
            self.proc = subprocess.Popen(
                [self.cfg.llama_server, "-m", self.model, "--host", "127.0.0.1", "--port", str(self.port),
                 "-c", str(self.ctx), "-np", str(self.slots), "--kv-unified", "-ngl", "999", "-fa", "on", "--fit", "off",
                 "--swa-full", "-ctxcp", "0",  # keep the whole prompt cache: 160 ms faster per whisper
                 "--jinja", "--reasoning-budget", "0", "--no-webui"],
                stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
        _tie_to_this_process(self.proc)

    def wait_ready(self, timeout: float = 120) -> None:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.proc and self.proc.poll() is not None:
                raise RuntimeError(f"{self.name} llama-server exited; see logs/llama_{self.name}.log")
            try:
                if httpx.get(self.url + "/health", timeout=1).status_code == 200:
                    return
            except httpx.TransportError:
                pass
            time.sleep(0.2)
        raise TimeoutError(f"{self.name} llama-server was not ready after {timeout:.0f}s")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None


def both_servers(cfg: Config) -> tuple[LlamaServer, LlamaServer]:
    return (LlamaServer(cfg, "mouth", cfg.mouth_model, cfg.mouth_port, cfg.mouth_ctx),
            LlamaServer(cfg, "subconscious", cfg.sub_model, cfg.sub_port, cfg.sub_ctx, slots=2))  # whispers and trust ratings


class ChatClient:
    """Streams text from one llama-server. Closing the generator early cancels the generation on the server."""

    def __init__(self, url: str):
        self.http = httpx.AsyncClient(base_url=url, timeout=httpx.Timeout(30, connect=2))

    async def stream(self, messages: list[dict], *, max_tokens: int, temperature: float, **extra):
        body = dict(messages=messages, max_tokens=max_tokens, temperature=temperature, stream=True,
                    cache_prompt=True, chat_template_kwargs={"enable_thinking": False}, **extra)
        async with self.http.stream("POST", "/v1/chat/completions", json=body) as r:
            if r.status_code != 200:
                raise RuntimeError(f"llama-server {r.status_code}: {(await r.aread())[:300]!r}")
            async for line in r.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                choices = json.loads(line[6:]).get("choices") or []
                text = choices[0]["delta"].get("content") if choices else None
                if text:
                    yield text

    async def complete(self, messages: list[dict], **kw) -> str:
        return "".join([t async for t in self.stream(messages, **kw)])

    async def digit(self, messages: list[dict]) -> float:
        """The model's 0 to 9 answer as an average over all ten digits, weighted by how likely it finds each one."""
        r = await self.http.post("/v1/chat/completions", json=dict(
            messages=messages, max_tokens=1, temperature=0, logprobs=True, top_logprobs=20, chat_template_kwargs={"enable_thinking": False}))
        r.raise_for_status()
        options = r.json()["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
        weights = {int(o["token"]): math.exp(o["logprob"]) for o in options if o["token"] in set("0123456789")}
        if sum(weights.values()) < 0.5:
            raise RuntimeError(f"expected a digit, got {options[0]['token']!r}")
        return sum(d * w for d, w in weights.items()) / sum(weights.values())

    async def close(self) -> None:
        await self.http.aclose()
