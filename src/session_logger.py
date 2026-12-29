"""Records a session: transcript.json plus one WAV per voice. All three share one clock that starts at 0 with the session."""
import json
import os
import struct
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from .config import TTS_RATE


def to_int16(audio: np.ndarray) -> np.ndarray:
    return audio if audio.dtype == np.int16 else (np.clip(audio, -1, 1) * 32767).astype(np.int16)


class WavTrack:
    """A mono 16-bit WAV you can write to at any time offset. Gaps are silence."""

    def __init__(self, path: Path, rate: int):
        self.rate, self.length = rate, 0
        self.f = open(path, "w+b")
        self._header()

    def _header(self):
        size = self.length * 2
        self.f.seek(0)
        self.f.write(struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + size, b"WAVE", b"fmt ", 16, 1, 1,
                                 self.rate, self.rate * 2, 2, 16, b"data", size))

    def write(self, start: int, audio: np.ndarray) -> None:
        pcm = to_int16(audio)
        self.f.seek(44 + start * 2)  # seeking past the end fills the gap with zeros
        self.f.write(pcm.tobytes())
        self.length = max(self.length, start + len(pcm))

    def cut(self, at: int) -> None:
        """Remove everything from sample `at` on, with a 5 ms fade so the edit does not click."""
        if at >= self.length:
            return
        n = min(at, self.rate // 200)
        if n:
            self.f.seek(44 + (at - n) * 2)
            tail = np.frombuffer(self.f.read(n * 2), np.int16)
            self.f.seek(44 + (at - n) * 2)
            self.f.write((tail * np.linspace(1, 0, len(tail))).astype(np.int16).tobytes())
        self.f.truncate(44 + at * 2)
        self.length = at

    def sync(self) -> None:
        self._header()
        self.f.flush()

    def close(self, length: int) -> None:
        if length > self.length:
            self.f.truncate(44 + length * 2)
            self.length = length
        self.sync()
        self.f.close()


class SessionLogger:
    def __init__(self, root: str, mic_rate: int, info: dict | None = None):
        self.start = time.perf_counter()
        now = datetime.now().astimezone()
        base = Path(root) / f"session_{now:%Y%m%d_%H%M%S}"
        self.dir, n = base, 1
        while self.dir.exists():
            n += 1
            self.dir = base.with_name(f"{base.name}_{n}")
        self.dir.mkdir(parents=True)
        self.user = WavTrack(self.dir / "user_audio.wav", mic_rate)
        self.mouth = WavTrack(self.dir / "mouth_audio.wav", TTS_RATE)
        self.data = {"session": self.dir.name, "started_at": now.isoformat(timespec="milliseconds"), "duration_s": 0.0,
                     "time_unit": "seconds from the start of the session; both WAV files start at 0 on the same clock",
                     "tracks": {"user": {"file": "user_audio.wav", "rate": mic_rate},
                                "mouth": {"file": "mouth_audio.wav", "rate": TTS_RATE}},
                     **(info or {}), "events": []}
        self.closed = False
        self.save()

    def t(self, clock: float | None = None) -> float:
        """Session time of a time.perf_counter() reading (default: now)."""
        return round((time.perf_counter() if clock is None else clock) - self.start, 3)

    def add(self, type: str, **fields) -> dict:
        event = {"type": type, **fields}
        self.data["events"].append(event)
        self.save()
        return event

    def save(self) -> None:
        if self.closed:
            return
        self.data["duration_s"] = self.t()
        self.data["events"].sort(key=lambda e: e["t0"])
        tmp = self.dir / "transcript.json.tmp"
        tmp.write_text(json.dumps(self.data, indent=1, ensure_ascii=False), encoding="utf-8")
        try:
            os.replace(tmp, self.dir / "transcript.json")
        except PermissionError:  # another program is reading it; the next save will catch up
            pass
        self.user.sync()
        self.mouth.sync()

    def user_audio(self, pcm: np.ndarray) -> None:
        """Microphone audio that has just arrived, so it ends now."""
        begin = int((time.perf_counter() - self.start) * self.user.rate) - len(pcm)
        # Stay sample-continuous unless the stream really had a gap.
        self.user.write(max(begin, self.user.length) if begin - self.user.length > self.user.rate // 4 else self.user.length, pcm)

    def mouth_audio(self, starts: float, audio: np.ndarray) -> None:
        self.mouth.write(int((starts - self.start) * self.mouth.rate), audio)

    def mouth_cut(self, at: float) -> None:
        self.mouth.cut(max(0, int((at - self.start) * self.mouth.rate)))

    def close(self) -> None:
        if self.closed:
            return
        for _ in range(5):
            self.save()
            if not (self.dir / "transcript.json.tmp").exists():
                break
            time.sleep(0.05)
        self.closed = True
        seconds = self.data["duration_s"]
        self.user.close(int(seconds * self.user.rate))
        self.mouth.close(int(seconds * self.mouth.rate))
