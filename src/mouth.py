"""The Fast Mouth: streams an answer from its LLM, speaks it clause by clause, and stops the moment it is interrupted."""
import asyncio
import time

import numpy as np

from .config import TTS_RATE, Config
from .prompts import MOUTH_SYSTEM, private_notes, trust_mood
from .subconscious import Thought, ThoughtSlot
from .voice import ClauseSplitter, speakable


class Turn:
    def __init__(self, id: str, user_text: str, thought: Thought | None):
        self.id, self.user_text, self.thought, self.trust = id, user_text, thought, ""
        self.asked = time.perf_counter()
        self.play_start: float | None = None   # when the first audio left for the speakers
        self.audio_s = 0.0                     # seconds of speech sent so far
        self.pieces: list[str] = []
        self.words: list[dict] = []            # timings in seconds from play_start
        self.first_audio_ms: int | None = None
        self.first_token_ms: int | None = None
        self.interrupted = False
        self.closed = False

    @property
    def text(self) -> str:
        return " ".join(self.pieces)

    def played(self, now: float) -> float:
        return 0.0 if self.play_start is None else min(now - self.play_start, self.audio_s)

    def spoken_text(self, now: float) -> str:
        """Only what was actually heard before the cut."""
        if not self.interrupted:
            return self.text
        return " ".join(w["w"] for w in self.words if w["t0"] < self.played(now))


class Mouth:
    def __init__(self, cfg: Config, stream, synth, slot: ThoughtSlot, on_event=lambda kind, **data: None):
        """stream(messages) -> async iterator of text. synth(text) -> (audio, words) (async)."""
        self.cfg, self.stream, self.synth, self.slot, self.on_event = cfg, stream, synth, slot, on_event
        self.history: list[dict] = []
        self.turn: Turn | None = None
        self.count = 0
        self.trust = 100.0  # 0 to 100, moved by Conversation after each reply
        self._task: asyncio.Task | None = None

    @property
    def speaking(self) -> bool:
        return bool(self.turn and self.turn.play_start is not None and not self.turn.closed)

    @property
    def busy(self) -> bool:
        return bool(self.turn and not self.turn.closed)

    def reply(self, user_text: str, about: int | None = None) -> asyncio.Task:
        """Start answering. Picks up the thought in the slot right now, if it is about this line; if there is none it does not wait."""
        self.interrupt()
        self.count += 1
        self.turn = Turn(f"m{self.count}", user_text, self.slot.take(about))
        self.history.append({"role": "user", "content": user_text})
        if self.turn.thought:
            self.on_event("injected", turn=self.turn, thought=self.turn.thought)
        self.turn.trust = trust_mood(self.trust)[0]
        self._task = asyncio.create_task(self._run(self.turn, self._messages(self.turn)))
        return self._task

    def _messages(self, turn: Turn) -> list[dict]:
        msgs = [{"role": "system", "content": MOUTH_SYSTEM}, *self._recent()]
        notes = private_notes(turn.thought.text if turn.thought else None, self.trust)
        if notes:  # only in this one prompt, never in the history, so a whisper cannot be repeated
            msgs[-1] = {"role": "user", "content": msgs[-1]["content"] + notes}
        return msgs

    def _recent(self) -> list[dict]:
        merged = []
        for m in self.history[-self.cfg.history_turns:]:
            if merged and merged[-1]["role"] == m["role"]:  # a reply was cut off before its first word
                merged[-1] = {"role": m["role"], "content": merged[-1]["content"] + " " + m["content"]}
            elif merged or m["role"] == "user":
                merged.append(m)
        return merged

    async def _run(self, turn: Turn, messages: list[dict]) -> None:
        pieces: asyncio.Queue = asyncio.Queue()
        writer = asyncio.create_task(self._write(turn, messages, pieces))
        try:
            while (piece := await pieces.get()) is not None:
                audio, words = await self.synth(piece)
                if len(audio) == 0:
                    continue
                now = time.perf_counter()
                if turn.play_start is None:
                    turn.play_start = now
                    turn.first_audio_ms = round((now - turn.asked) * 1000)
                    self.on_event("speaking", turn=turn)
                elif now - turn.play_start > turn.audio_s:  # the speakers ran dry: the next piece starts now, not back then
                    turn.audio_s = now - turn.play_start
                at = turn.audio_s
                turn.words += [{"w": w["w"], "t0": round(w["t0"] + at, 3), "t1": round(w["t1"] + at, 3)} for w in words]
                turn.pieces.append(piece)
                turn.audio_s = at + len(audio) / TTS_RATE
                self.on_event("audio", turn=turn, text=piece, audio=audio, at=at, words=words)
            await writer
            if turn.pieces:
                self.on_event("written", turn=turn)
            if turn.play_start is not None:
                await asyncio.sleep(max(0, turn.play_start + turn.audio_s - time.perf_counter()))
        except Exception as e:
            self.on_event("error", message=f"{type(e).__name__}: {e}")
        finally:
            writer.cancel()
        self._close(turn)

    async def _write(self, turn: Turn, messages: list[dict], out: asyncio.Queue) -> None:
        try:
            split = ClauseSplitter()
            async for text in self.stream(messages):
                if turn.first_token_ms is None:
                    turn.first_token_ms = round((time.perf_counter() - turn.asked) * 1000)
                for piece in split.push(text):
                    if piece := speakable(piece):
                        out.put_nowait(piece)
            for piece in split.flush():
                if piece := speakable(piece):
                    out.put_nowait(piece)
        finally:
            out.put_nowait(None)

    def interrupt(self) -> bool:
        """Cut the voice off now. The history keeps only the words that were heard."""
        turn = self.turn
        if not turn or turn.closed:
            return False
        turn.interrupted = True
        if self._task:
            self._task.cancel()
        self._close(turn)
        return True

    def _close(self, turn: Turn) -> None:
        if turn.closed:
            return
        turn.closed = True
        now = time.perf_counter()
        heard = turn.spoken_text(now)
        if heard:
            self.history.append({"role": "assistant", "content": heard + ("—" if turn.interrupted else "")})
        self.on_event("done", turn=turn, heard=heard, played_s=turn.played(now))
