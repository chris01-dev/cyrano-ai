"""Gate 1: both brains live in VRAM together, under 28 GB, and a whisper takes under 800 ms."""
import statistics
import time

import psutil
import pytest

from src.prompts import PRESETS, sub_messages
from tests.conftest import vram_mib

pytestmark = pytest.mark.live
CHAT = ["User: Hey! I just made myself some toast.", "Assistant: Oh, how lovely! What did you put on it?", "User: Just butter. Then I'm walking the dog."]


async def test_both_brains_resident_and_whisper_fast(engines):
    times, lines = [], []
    for i in range(12):
        persona = PRESETS[list(PRESETS)[i]]
        t = time.perf_counter()
        lines.append(await engines.sub_complete(sub_messages(persona, CHAT, lines[-6:])))
        times.append((time.perf_counter() - t) * 1000)
    await engines.mouth_llm.complete([{"role": "user", "content": "Say hello."}], max_tokens=10, temperature=0)
    used = vram_mib()
    print(f"\nVRAM {used} MiB in total, {used - engines.vram_before} MiB of it Cyrano")
    print(f"whisper ms: median {statistics.median(times):.0f}, max {max(times):.0f}, all {[round(t) for t in times]}")
    for line in lines:
        print("  ", line)
    assert all(s.proc.poll() is None for s in engines.servers)
    # Fully on the GPU: neither llama-server may be holding its model weights in private system memory.
    for s in engines.servers:
        log = open(f"logs/llama_{s.name}.log", encoding="utf8", errors="replace").read()
        assert "offloaded" not in log or any(a == b for a, b in __import__("re").findall(r"offloaded (\d+)/(\d+) layers", log))
        assert psutil.pid_exists(s.proc.pid)
    assert used < 28 * 1024
    assert max(times) < 800
    assert all(line.strip() for line in lines)


async def test_whisper_invents_nothing_from_noise(engines):
    import numpy as np
    rng = np.random.default_rng(0)
    heard = [(await engines.transcribe((rng.normal(0, level, 32000)).astype(np.float32), True))[0] for level in (0, 0.003, 0.03)]
    print("\nheard in silence, hiss and loud noise:", heard)
    assert all(len(h.split()) < 6 for h in heard)
