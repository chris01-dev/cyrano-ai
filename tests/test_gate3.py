"""Gate 3: start the real server, hold a real 3-turn spoken conversation over the WebSocket, inject a whisper by hand, check the recording."""
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
import wave

import httpx
import numpy as np
import psutil
import pytest
import websockets
import websockets.exceptions
from scipy.signal import resample_poly

from src.config import ROOT, Config

pytestmark = pytest.mark.live
PORT = 8790
LINES = ["Hi there! I just made myself some toast.", "Just butter. Now I am going to walk the dog.", "She is a golden retriever, and her name is Biscuit."]


@pytest.fixture(scope="module")
def spoken():
    """The three user lines, spoken by a different Kokoro voice, at 48 kHz."""
    code = ("import sys, numpy as np; from src.config import Config; from src.voice import Kokoro; k = Kokoro(Config());"
            "np.savez(sys.argv[1], *[k.synth(t, 'am_michael')[0] for t in sys.argv[2:]])")
    path = ROOT / "logs/test_user_lines.npz"
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        subprocess.run([sys.executable, "-W", "ignore", "-c", code, str(path), *LINES], cwd=ROOT, check=True,
                       env={**os.environ, "HF_HUB_OFFLINE": "0"})  # setup does not download this second voice
    z = np.load(path)
    return [(np.clip(resample_poly(z[f"arr_{i}"], 2, 1), -1, 1) * 32000).astype(np.int16) for i in range(3)]


async def test_three_turn_conversation(spoken, tmp_path):
    env = {**os.environ, "CYRANO_PORT": str(PORT), "CYRANO_MOUTH_PORT": "8791", "CYRANO_SUB_PORT": "8792",
           "CYRANO_RECORDINGS": os.environ.get("CYRANO_TEST_RECORDINGS", str(tmp_path)), "PYTHONUTF8": "1"}
    log = open(ROOT / "logs/test_server.log", "w")
    server = subprocess.Popen([sys.executable, "-W", "ignore", "-m", "src.server"], cwd=ROOT, env=env, stdout=log, stderr=log,
                              creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    try:
        for _ in range(200):
            assert server.poll() is None, "the server exited; see logs/test_server.log"
            try:
                if httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=1).json()["ready"]:
                    break
            except httpx.TransportError:
                await asyncio.sleep(0.3)
        children = psutil.Process(server.pid).children(recursive=True)
        assert sum(c.name() == "llama-server.exe" for c in children) == 2
        assert "<title>Speaker and Subconscious</title>" in httpx.get(f"http://127.0.0.1:{PORT}/").text

        with pytest.raises(websockets.exceptions.InvalidStatus):  # other websites are kept out
            async with websockets.connect(f"ws://127.0.0.1:{PORT}/ws", origin="https://evil.example"):
                pass

        got, audio, idle = [], bytearray(), asyncio.Event()
        async with websockets.connect(f"ws://127.0.0.1:{PORT}/ws", max_size=None) as ws:
            async def listen():
                async for m in ws:
                    if isinstance(m, bytes):
                        audio.extend(m)
                        continue
                    m = json.loads(m)
                    got.append(m)
                    if m["type"] == "state":
                        idle.set() if m["state"] == "LISTENING" else idle.clear()
            listener = asyncio.create_task(listen())
            queue: list[np.ndarray] = []
            pending = np.zeros(0, np.int16)
            live = True

            async def microphone():  # a real microphone never stops: silence between the lines
                nonlocal pending
                t = time.perf_counter()
                while live:
                    if len(pending) < 1536:
                        pending = np.concatenate([pending, queue.pop(0) if queue else np.zeros(1536, np.int16)])
                    await ws.send(pending[:1536].tobytes())
                    pending = pending[1536:]
                    t += 0.032
                    await asyncio.sleep(max(0, t - time.perf_counter()))

            await ws.send(json.dumps({"type": "start", "mic_rate": 48000, "preset": "paranoid"}))
            sender = asyncio.create_task(microphone())
            for i, line in enumerate(spoken):
                replies = sum(m["type"] == "reply_timing" for m in got)
                if i == 1:
                    await ws.send(json.dumps({"type": "preset", "preset": "phobia"}))
                    await ws.send(json.dumps({"type": "inject"}))
                    await asyncio.sleep(0.7)
                queue.append(line)
                for _ in range(300):
                    await asyncio.sleep(0.1)
                    if sum(m["type"] == "reply_timing" for m in got) > replies:
                        break
                else:
                    pytest.fail(f"no reply to line {i + 1}: {got[-5:]}")
                await asyncio.wait_for(idle.wait(), 25)
            await ws.send(json.dumps({"type": "stop"}))
            for _ in range(50):
                await asyncio.sleep(0.1)
                if got[-1]["type"] == "saved" or any(m["type"] == "saved" for m in got):
                    break
            live = False
            await sender
            listener.cancel()

        folder = next(m["dir"] for m in got if m["type"] == "saved")
        data = json.load(open(folder + "/transcript.json", encoding="utf8"))
        users, whispers, mouths = ([e for e in data["events"] if e["type"] == k] for k in ("user", "whisper", "mouth"))
        for e in data["events"]:
            extra = {"whisper": lambda: f"{e['latency_ms']} ms, {e['trigger']}, {e['status']}", "mouth": lambda: f"reply gap {e['reply_gap_ms']} ms", "user": lambda: "", "trust": lambda: f"{e['percent']}%, {e['change']:+d}, suspicion {e['suspicion']}"}[e["type"]]()
            print(f"\n{e['t0']:6.2f} {e['type']:8} {e.get('text', '')}  [{extra}]", end="")
        print()
        assert not [m for m in got if m["type"] == "error"]
        assert sum(e["type"] == "trust" for e in data["events"]) == 3
        assert len(users) == 3 and len(mouths) == 3
        assert "toast" in users[0]["text"].lower() and "biscuit" in users[2]["text"].lower()
        manual = next(w for w in whispers if w["trigger"] == "manual")
        assert manual["status"] == "injected" and manual["preset"] == "phobia" and mouths[1]["whisper_id"] == manual["id"]
        assert all(0 < w["latency_ms"] < 800 for w in whispers)
        assert max(m["reply_gap_ms"] for m in mouths) < 1500
        assert len(audio) > 24000 * 2 and np.abs(np.frombuffer(bytes(audio), np.int16)).max() > 3000
        for name, events in (("user", users), ("mouth", mouths)):
            with wave.open(f"{folder}/{name}_audio.wav") as w:
                pcm, rate = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(float), w.getframerate()
            assert abs(len(pcm) / rate - data["duration_s"]) < 0.05
            for e in events:  # there is sound where the transcript says there is
                assert np.sqrt((pcm[int(e["t0"] * rate):int(e["t1"] * rate)] ** 2).mean()) > 300
    finally:
        kids = psutil.Process(server.pid).children(recursive=True) if server.poll() is None else []
        if server.poll() is None:
            server.send_signal(signal.CTRL_BREAK_EVENT)
        try:
            server.wait(20)
        except subprocess.TimeoutExpired:
            server.kill()
            pytest.fail("the server did not shut down by itself")
    log.close()
    assert "Speaker has stopped." in (ROOT / "logs/test_server.log").read_text(encoding="utf8")
    _, alive = psutil.wait_procs(kids, timeout=5)
    assert not alive, "processes were left running"
