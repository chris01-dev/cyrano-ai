"""The web server. Run with run_cyrano.ps1, or: python -m src.server"""
import asyncio
import faulthandler
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import uvicorn
from scipy.signal import resample_poly
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import ROOT, Config
from .conversation import Conversation
from .llm import ChatClient, both_servers
from .prompts import DEFAULT_CUSTOM, MOUTH_SYSTEM, PRESETS, judge_messages, sub_messages


class Engines:
    """Every model, loaded once and kept in VRAM. Whisper and Kokoro each get their own thread; the LLMs are separate processes."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.names = {"mouth": Path(cfg.mouth_model).stem, "subconscious": Path(cfg.sub_model).stem,
                      "ears": f"faster-whisper {cfg.whisper_model}", "voice": f"Kokoro-82M {cfg.tts_voice}"}
        self.stt_thread, self.tts_thread = ThreadPoolExecutor(1, "whisper"), ThreadPoolExecutor(1, "kokoro")
        self.servers = both_servers(cfg)

    async def load(self) -> None:
        for s in self.servers:
            s.start()
        # Whisper first: it sets up the shared CUDA libraries that Kokoro then uses.
        from .ears import Whisper, silero_prob
        from .voice import Kokoro
        self.vad = silero_prob
        loop = asyncio.get_running_loop()
        self.whisper = await loop.run_in_executor(self.stt_thread, Whisper, self.cfg)
        self.kokoro = await loop.run_in_executor(self.tts_thread, Kokoro, self.cfg)
        # Run real speech through Whisper too, so the first sentence of a session is as quick as the rest.
        speech = resample_poly((await self.synth("Hello there, how are you today? I just made myself some toast."))[0], 2, 3).astype(np.float32)
        for words in (True, False, True):
            await self.transcribe(speech, words)
        for s in self.servers:
            await asyncio.to_thread(s.wait_ready)
        self.mouth_llm, self.sub_llm = (ChatClient(s.url) for s in self.servers)
        hello = [{"role": "system", "content": MOUTH_SYSTEM}, {"role": "user", "content": "Hello!"}]
        for _ in range(3):
            await asyncio.gather(self.mouth_llm.complete(hello, max_tokens=24, temperature=0),
                                 self.sub_complete(sub_messages(PRESETS["paranoid"], ["User: Hello!"], [])),
                                 self.synth("Oh, that sounds lovely!"), self.judge(judge_messages("Hello!", "Hello there!")))

    async def transcribe(self, audio, words):
        return await asyncio.get_running_loop().run_in_executor(self.stt_thread, self.whisper.transcribe, audio, words)

    async def synth(self, text):
        return await asyncio.get_running_loop().run_in_executor(self.tts_thread, self.kokoro.synth, text)

    def mouth_stream(self, messages):
        return self.mouth_llm.stream(messages, max_tokens=self.cfg.mouth_max_tokens, temperature=self.cfg.mouth_temperature)

    async def sub_complete(self, messages):
        return await self.sub_llm.complete(messages, max_tokens=self.cfg.sub_max_tokens, temperature=self.cfg.sub_temperature)

    async def sub_warm(self, messages) -> None:
        await self.sub_llm.complete(messages, max_tokens=1, temperature=0)

    async def judge(self, messages) -> float:
        return await self.sub_llm.digit(messages)

    async def unload(self) -> None:
        for llm in (getattr(self, "mouth_llm", None), getattr(self, "sub_llm", None)):
            if llm:
                await llm.close()
        for s in self.servers:
            await asyncio.to_thread(s.stop)
        self.stt_thread.shutdown(wait=False, cancel_futures=True)
        self.tts_thread.shutdown(wait=False, cancel_futures=True)


def create_app(cfg: Config, engines=None) -> FastAPI:
    engines = engines or Engines(cfg)
    in_use = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(app):
        try:
            await engines.load()
            print(f"\nSpeaker is ready: http://{cfg.host}:{cfg.port}\n", flush=True)
            yield
        finally:
            print("Stopping Speaker...", flush=True)
            await engines.unload()
            print("Speaker has stopped.", flush=True)

    app = FastAPI(lifespan=lifespan)

    @app.get("/")
    async def page():
        return FileResponse(ROOT / "web/index.html", headers={"Cache-Control": "no-store"})

    @app.get("/health")
    async def health():
        return {"ready": True, "models": engines.names}

    app.mount("/web", StaticFiles(directory=ROOT / "web"))

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        # Only this page may connect: without this, any website open in the browser could reach the microphone session.
        if sock.headers.get("origin") not in (None, f"http://{cfg.host}:{cfg.port}", f"http://localhost:{cfg.port}"):
            await sock.close(1008)
            return
        await sock.accept()
        out: asyncio.Queue = asyncio.Queue()
        out.put_nowait({"type": "hello", "models": engines.names, "example": DEFAULT_CUSTOM,
                        "presets": [{"key": k, "label": v.label, "hostile": v.hostile} for k, v in PRESETS.items()]})

        async def sender():
            while True:
                m = await out.get()
                await (sock.send_bytes(m) if isinstance(m, bytes) else sock.send_text(json.dumps(m, ensure_ascii=False)))

        send_task = asyncio.create_task(sender())
        talk: Conversation | None = None

        async def finish():
            nonlocal talk
            if talk:
                done, talk = talk, None
                try:
                    out.put_nowait({"type": "saved", "dir": await done.close()})
                finally:
                    in_use.release()

        try:
            while True:
                m = await sock.receive()
                if m["type"] == "websocket.disconnect":
                    break
                if m.get("bytes") is not None:
                    if talk:
                        talk.mic(np.frombuffer(m["bytes"], np.int16))
                    continue
                d = json.loads(m["text"])
                kind = d.get("type")
                if kind == "start" and not talk:
                    if in_use.locked():
                        out.put_nowait({"type": "error", "message": "Speaker is already in a session in another tab. Stop that one first."})
                        continue
                    await in_use.acquire()
                    try:
                        talk = Conversation(cfg, engines, out.put_nowait, int(d.get("mic_rate", 48000)),
                                            d.get("preset", "paranoid"), d.get("custom"), d.get("hostile", True), d.get("name", "Custom"))
                    except BaseException:
                        in_use.release()
                        raise
                    out.put_nowait({"type": "started", "session": talk.log.dir.name})
                elif kind == "stop":
                    await finish()
                elif kind == "preset" and talk:
                    talk.set_preset(d.get("preset", ""), d.get("custom"), d.get("hostile", True), d.get("name", "Custom"))
                elif kind == "inject" and talk:
                    talk.inject_now()
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            await finish()
            send_task.cancel()

    return app


if __name__ == "__main__":
    cfg = Config()
    server = uvicorn.Server(uvicorn.Config(create_app(cfg), host=cfg.host, port=cfg.port, log_level="warning", timeout_graceful_shutdown=3))
    normal_exit = server.handle_exit

    def handle_exit(sig, frame):
        print("Stop requested.", flush=True)
        faulthandler.dump_traceback_later(10, exit=True)  # never hang: say where it was stuck and leave
        normal_exit(sig, frame)

    server.handle_exit = handle_exit
    try:
        server.run()
    except KeyboardInterrupt:  # Ctrl+C: everything has already been stopped in order
        pass
