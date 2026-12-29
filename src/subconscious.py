"""The Slow Subconscious: reads the conversation and leaves one intrusive thought in a slot. Nobody ever waits for it."""
import asyncio
import re
import threading
import time
from dataclasses import dataclass, field

from .config import Config
from .prompts import DEFAULT_CUSTOM, PRESETS, custom_persona, sub_messages


@dataclass
class Thought:
    id: str
    text: str
    preset: str
    trigger: str        # "utterance" | "speech" | "manual"
    latency_ms: int
    created: float = field(default_factory=time.perf_counter)
    about: int | None = None  # which of the user's lines it is about, counted from 1


class ThoughtSlot:
    """The only link between the two brains: holds at most one thought. put() and take() never block on any work."""

    def __init__(self, ttl_s: float, on_dropped=lambda thought, why: None, clock=time.perf_counter):
        self.ttl, self.on_dropped, self.clock = ttl_s, on_dropped, clock
        self._lock = threading.Lock()
        self._thought: Thought | None = None

    def put(self, thought: Thought) -> None:
        with self._lock:
            old, self._thought = self._thought, thought
        if old:
            self.on_dropped(old, "replaced" if self._fresh(old) else "expired")

    def take(self, about: int | None = None) -> Thought | None:
        """The fresh thought, once. Stale ones are thrown away, and so are ones about an earlier line: a late joke is not funny."""
        with self._lock:
            t, self._thought = self._thought, None
        if t and not self._fresh(t):
            self.on_dropped(t, "expired")
            return None
        if t and about is not None and t.about != about and t.trigger != "manual":
            self.on_dropped(t, "late")
            return None
        return t

    def peek(self) -> Thought | None:
        with self._lock:
            t = self._thought
        return t if t and self._fresh(t) else None

    def _fresh(self, t: Thought) -> bool:
        return self.clock() - t.created <= self.ttl


def tidy(text: str) -> str:
    """One clean line, whatever the model wrapped around it."""
    text = re.sub(r"[\"“”*]", "", re.sub(r"\s+", " ", text)).strip(" -'")
    text = re.sub(r"^(whisper|thought|directive|line)\s*:\s*", "", text, flags=re.I)
    text = re.sub(r"^([A-Z][a-z ]{2,20}:) (?:[A-Z][a-z]+(?: them)?): ", r"\1 ", text)  # "Refuse: Tell them: ..."
    m = re.match(r".+?(?<!\bMr)(?<!\bMs)(?<!\bMrs)(?<!\bDr)(?<!\bSt)[.!?]+(?=\s|$)", text)
    return (m.group(0) if m else text).strip()


class Subconscious:
    def __init__(self, cfg: Config, complete, transcript, slot: ThoughtSlot, on_event=lambda kind, **data: None, warm=None):
        """complete(messages) -> text (async). warm(messages) (async, optional) lets the model read a prompt in advance. transcript() -> list of "User: ..." lines."""
        self.cfg, self.complete, self.transcript, self.slot, self.on_event, self.warm = cfg, complete, transcript, slot, on_event, warm
        self.preset, self.custom = "paranoid", DEFAULT_CUSTOM
        self.hostile, self.name = True, "Custom"  # used by the custom personality only
        self.earlier: list[str] = []
        self.speech_s = 0.0
        self.count = 0
        self._wake = asyncio.Event()
        self._trigger: str | None = None
        self._thinking: str | None = None

    def request(self, trigger: str) -> None:
        """Ask for a thought and return at once. "utterance": the user finished saying something, so drop whatever is being
        thought and use the new words. "speech": the timer, only when idle. A manual request outranks both."""
        if trigger != "manual":
            waiting = self.slot.peek()
            if "manual" in (self._trigger, self._thinking) or (waiting and waiting.trigger == "manual"):
                return
            if trigger == "speech" and self._thinking:
                return
        self._trigger = trigger
        self.speech_s = 0.0
        self._wake.set()

    def heard_speech(self, seconds: float) -> None:
        """Called while anyone is speaking. Every cooldown's worth of speech earns a whisper."""
        self.speech_s += seconds
        if self.speech_s >= self.cfg.sub_cooldown_s:
            self.request("speech")

    async def run(self) -> None:
        while True:
            await self._wake.wait()
            self._wake.clear()
            self._thinking, self._trigger = self._trigger, None
            job, newer = asyncio.create_task(self._think(self._thinking)), asyncio.create_task(self._wake.wait())
            try:
                await asyncio.wait({job, newer}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                job.cancel()  # does nothing if it has finished
                newer.cancel()
                self._thinking = None

    def _messages(self, lines: list[str]) -> list[dict]:
        who = PRESETS.get(self.preset) or custom_persona(self.name, self.custom, self.hostile)
        return sub_messages(who, lines[-self.cfg.sub_context_lines:], self.earlier[-6:], self.count)

    async def warm_up(self) -> None:
        """The user has started talking: read everything but their new words now, so the whisper is quick when they stop."""
        if self.warm and not self._thinking:
            await self.warm(self._messages([*self.transcript(), "User: "]))

    async def _think(self, trigger: str) -> None:
        preset, lines = self.preset, self.transcript()
        self.on_event("thinking", trigger=trigger)
        t = time.perf_counter()
        try:
            messages = self._messages(lines)
            for _ in range(3):  # with little new to go on it sometimes repeats itself word for word: ask again
                text = tidy(await asyncio.wait_for(self.complete(messages), 8))
                if text not in self.earlier:
                    break
            if not text:
                raise RuntimeError("empty whisper")
        except Exception as e:  # a broken Subconscious must never take the conversation down
            self.on_event("error", trigger=trigger, message=f"{type(e).__name__}: {e}")
            return
        self.count += 1
        thought = Thought(f"w{self.count}", text, self.name if preset == "custom" else preset, trigger,
                          round((time.perf_counter() - t) * 1000), about=sum(x.startswith("User: ") for x in lines))
        self.earlier.append(text)
        self.on_event("thought", thought=thought)
        self.slot.put(thought)
