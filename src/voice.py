"""Speaking: Kokoro text-to-speech on the GPU, one clause at a time."""
import re

import numpy as np

from .config import TTS_RATE, Config

_SENTENCE = re.compile(r'[.!?…]+["\')\]]*\s')
_CLAUSE = re.compile(r"[,;:—–]\s")


class ClauseSplitter:
    """Cuts streaming LLM text into speakable pieces. The first piece may end at a comma so the voice starts sooner."""

    def __init__(self, first_min: int = 24):
        self.buf, self.first, self.first_min, self.aside = "", True, first_min, False

    def push(self, text: str) -> list[str]:
        for ch in text:  # drop [private asides], even when they arrive in pieces
            if ch in "[]":
                self.aside = ch == "["
            elif not self.aside:
                self.buf += ch
        out = []
        while (cut := self._cut()) is not None:
            piece, self.buf = self.buf[:cut].strip(), self.buf[cut:]
            if piece:
                out.append(piece)
                self.first = False
        return out

    def _cut(self):
        for m in _SENTENCE.finditer(self.buf):
            if m.end() >= 12:  # keep "Oh!" with what follows it
                return m.end()
        for m in _CLAUSE.finditer(self.buf):
            if m.end() >= (self.first_min if self.first else 140):
                return m.end()
        return None

    def flush(self) -> list[str]:
        piece, self.buf = self.buf.strip(), ""
        return [piece] if piece else []


def speakable(text: str) -> str:
    """Drop what a voice should not read out: markdown, stage directions, emoji."""
    text = re.sub(r"\[[^\]]*\]", "", text)
    text = re.sub(r"\*[^*]{1,40}\*(?=\s*$)|[*_#`~]", "", text)
    text = re.sub(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F]", "", text)
    return re.sub(r"\s+", " ", text).strip()


class Kokoro:
    def __init__(self, cfg: Config):
        from kokoro import KPipeline
        self.voice, self.speed = cfg.tts_voice, cfg.tts_speed
        self.pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device="cuda")
        for t in ("Hi.", "Hello there, how are you?", "It is lovely to meet you, and I would love to hear all about your day."):
            self.synth(t)

    def synth(self, text: str, voice: str | None = None) -> tuple[np.ndarray, list[dict]]:
        """Returns 24 kHz float audio, trimmed of dead air, and word timings in seconds from its start."""
        audio, words, offset = [], [], 0.0
        for r in self.pipe(text, voice=voice or self.voice, speed=self.speed):
            if r.audio is None:
                continue
            a = r.audio.detach().cpu().numpy().astype(np.float32)
            for t in r.tokens or []:
                if t.start_ts is not None and t.end_ts is not None and re.search(r"\w", t.text):
                    words.append({"w": t.text, "t0": offset + float(t.start_ts), "t1": offset + float(t.end_ts)})
            offset += len(a) / TTS_RATE
            audio.append(a)
        if not audio:
            return np.zeros(0, np.float32), []
        a = np.concatenate(audio)
        loud = np.flatnonzero(np.abs(a) > 0.01)
        if len(loud) == 0:
            return np.zeros(0, np.float32), []
        lo = max(0, loud[0] - int(0.03 * TTS_RATE))
        hi = min(len(a), loud[-1] + int(0.16 * TTS_RATE))
        end = float(hi - lo) / TTS_RATE
        for w in words:
            w["t0"] = round(min(max(w["t0"] - float(lo) / TTS_RATE, 0), end), 3)
            w["t1"] = round(min(max(w["t1"] - float(lo) / TTS_RATE, 0), end), 3)
        return a[lo:hi], words
