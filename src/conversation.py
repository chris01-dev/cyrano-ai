"""One recorded session: microphone in, two brains, voice out. Everything here runs on the event loop and never waits on a GPU."""
import asyncio
import time

import numpy as np
from scipy.signal import firwin, lfilter

from .config import MIC_RATE, Config
from .ears import TurnDetector
from .mouth import Mouth
from .prompts import PRESETS, judge_messages, trust_after, trust_mood
from .session_logger import SessionLogger, to_int16
from .subconscious import Subconscious, ThoughtSlot


class Downsampler:
    """Streaming 48 kHz (or any multiple of 16 kHz) to 16 kHz."""

    def __init__(self, rate: int):
        if rate % MIC_RATE:
            raise ValueError(f"microphone rate must be a multiple of {MIC_RATE}, got {rate}")
        self.step = rate // MIC_RATE
        self.taps = firwin(16 * self.step + 1, 0.92 / self.step) if self.step > 1 else None
        self.state = np.zeros(16 * self.step)
        self.skip = 0

    def __call__(self, pcm: np.ndarray) -> np.ndarray:
        x = pcm.astype(np.float32) / 32768
        if self.step == 1:
            return x
        y, self.state = lfilter(self.taps, 1.0, x, zi=self.state)
        out = y[self.skip::self.step]
        self.skip = (self.skip - len(y)) % self.step
        return out.astype(np.float32)


class Conversation:
    def __init__(self, cfg: Config, engines, send, mic_rate: int = 48000, preset: str = "paranoid", custom: str | None = None,
                 hostile: bool = True, name: str = "Custom"):
        """send(dict | bytes) must return at once. engines: see server.Engines."""
        self.cfg, self.engines, self.send = cfg, engines, send
        self.log = SessionLogger(cfg.recordings, mic_rate, {"models": engines.names})
        self.down = Downsampler(mic_rate)
        self.mic_rate = mic_rate
        self.ears = TurnDetector(cfg, engines.vad())
        self.slot = ThoughtSlot(cfg.thought_ttl_s, self._thought_dropped)
        self.sub = Subconscious(cfg, engines.sub_complete, self.transcript, self.slot, self._sub_event, getattr(engines, "sub_warm", None))
        self.mouth = Mouth(cfg, engines.mouth_stream, engines.synth, self.slot, self._mouth_event)
        self.set_preset(preset, custom, hostile, name)
        self.lines: list[str] = []
        self.partial = self.carry = ""
        self.early: asyncio.Task | None = None     # transcription started at the first short silence
        self.partial_task: asyncio.Task | None = None
        self.whispers: dict[str, dict] = {}
        self.turn_ended = 0.0
        self.tasks: set[asyncio.Task] = set()
        self._spawn(self.sub.run())
        self.state = ""
        self._state("LISTENING")

    # ---- controls ----
    def set_preset(self, preset: str, custom: str | None = None, hostile: bool = True, name: str = "Custom") -> None:
        if preset in PRESETS or preset == "custom":
            self.sub.preset = preset
        if custom is not None:
            self.sub.custom = str(custom)[:1000]
        self.sub.hostile, self.sub.name = bool(hostile), str(name)[:40] or "Custom"

    def inject_now(self) -> None:
        self.sub.request("manual")

    async def close(self) -> str:
        self.mouth.interrupt()
        for t in list(self.tasks):
            t.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        for w in self.whispers.values():
            if w["status"] == "waiting":
                w["status"] = "unused"
        self.log.close()
        return str(self.log.dir)

    # ---- hearing ----
    def mic(self, pcm: np.ndarray) -> None:
        self.log.user_audio(pcm)
        self.ears.mouth_speaking = self.mouth.speaking
        for kind, audio in self.ears.feed(self.down(pcm)):
            getattr(self, "_on_" + kind)(audio)
        if self.ears.active and self.lines:  # long stretches of the user talking; their words are what whispers are about
            self.sub.heard_speech(len(pcm) / self.mic_rate)

    def _on_start(self, _):
        self.early = None
        speaking = self.mouth.speaking
        cut = self.mouth.interrupt()
        self._state("INTERRUPTED" if cut and speaking else "LISTENING")
        if self.lines:
            self._spawn(self.sub.warm_up())

    def _on_partial(self, audio):
        if self.partial_task is None or self.partial_task.done():
            self.partial_task = self._spawn(self._show_partial(audio))

    async def _show_partial(self, audio):
        text, _ = await self.engines.transcribe(audio, False)
        if text and self.ears.active:
            self.partial = text
            self.send({"type": "partial", "text": self._joined(text)})

    def _on_pause(self, audio):
        self.early = self._spawn(self._hear_early(audio))

    async def _hear_early(self, audio):
        """The user has gone quiet and is probably done. Whisper about what they said now, so it is ready if the turn ends."""
        text, words = await self.engines.transcribe(audio, True)
        if self.lines and any(ch.isalnum() for ch in text):  # the first reply of a session stays innocent
            self.partial = text
            self.sub.request("utterance")
        return text, words

    def _on_resume(self, _):
        self.early = None

    def _on_discard(self, _):
        self._state("LISTENING")

    def _on_end(self, audio):
        ended = time.perf_counter()
        early, self.early = self.early, None
        self._spawn(self._finish(audio, early, ended))

    async def _finish(self, audio, early, ended):
        text, words = await (early or self.engines.transcribe(audio, True))
        self.partial = ""
        if not any(ch.isalnum() for ch in text):
            self.send({"type": "partial", "text": ""})
            if not self.ears.active:
                self._state("LISTENING")
            return
        begin = max(0.0, self.log.t(ended) - len(audio) / MIC_RATE)
        words = [{"w": w["w"], "t0": round(begin + w["t0"], 3), "t1": round(begin + w["t1"], 3)} for w in words]
        self.log.add("user", t0=words[0]["t0"] if words else round(begin, 3),
                     t1=words[-1]["t1"] if words else self.log.t(ended), text=text, words=words)
        self.lines.append("User: " + text)
        self.send({"type": "user", "text": text})
        if self.ears.active:  # already talking again: answer both parts together afterwards
            self.carry = self._joined(text)
            return
        text, self.carry = self._joined(text), ""
        self.turn_ended = ended
        self._state("LISTENING")
        self.mouth.reply(text, about=len([x for x in self.lines if x.startswith("User: ")]))   # takes the thought that is ready now, if any

    def _joined(self, text: str) -> str:
        return f"{self.carry} {text}".strip()

    def transcript(self) -> list[str]:
        lines = list(self.lines)
        if self.mouth.busy and self.mouth.turn.pieces:
            lines.append("Assistant (speaking now): " + self.mouth.turn.text)
        if self.partial:
            lines.append("User: " + self.partial)
        return lines

    # ---- events from the two brains ----
    def _sub_event(self, kind: str, **d) -> None:
        if kind == "thought":
            t = d["thought"]
            arrived = self.log.t(t.created)
            self.whispers[t.id] = self.log.add("whisper", id=t.id, t0=round(arrived - t.latency_ms / 1000, 3), t1=arrived,
                                               text=t.text, latency_ms=t.latency_ms, preset=t.preset, trigger=t.trigger, status="waiting")
            self.send({"type": "whisper", "id": t.id, "text": t.text, "latency_ms": t.latency_ms, "preset": t.preset,
                       "trigger": t.trigger, "ttl_s": self.cfg.thought_ttl_s})
        elif kind == "thinking":
            self.send({"type": "sub_thinking", "trigger": d["trigger"]})
        else:
            self.send({"type": "error", "message": "Subconscious: " + d["message"]})

    def _thought_dropped(self, thought, why: str) -> None:
        self.whispers[thought.id]["status"] = why
        self.send({"type": "whisper_dropped", "id": thought.id, "why": why})

    def _mouth_event(self, kind: str, **d) -> None:
        turn = d.get("turn")
        if kind == "injected":
            t = d["thought"]
            self.whispers[t.id].update(status="injected", t_injected=self.log.t(), mouth_id=turn.id)
            self.send({"type": "injected", "id": t.id, "turn": turn.id, "age_ms": round((time.perf_counter() - t.created) * 1000)})
        elif kind == "speaking":
            gap = round((turn.play_start - self.turn_ended) * 1000 + self.cfg.end_ms)
            turn.reply_gap_ms = gap
            self._state("SPEAKING")
            self.send({"type": "reply_timing", "turn": turn.id, "first_audio_ms": turn.first_audio_ms, "reply_gap_ms": gap})
        elif kind == "audio":
            self.log.mouth_audio(turn.play_start + d["at"], d["audio"])
            self.send({"type": "speech", "turn": turn.id, "text": d["text"], "words": d["words"],
                       "whisper": turn.thought.id if turn.thought else None})
            self.send(to_int16(d["audio"]).tobytes())
        elif kind == "written":
            self._spawn(self._judge(turn))
        elif kind == "done":
            if turn.interrupted:
                self.log.mouth_cut(time.perf_counter())
                self.send({"type": "cut", "turn": turn.id})
            if turn.play_start is not None:
                begin = self.log.t(turn.play_start)
                words = [{"w": w["w"], "t0": round(begin + w["t0"], 3), "t1": round(begin + w["t1"], 3)}
                         for w in turn.words if w["t0"] < d["played_s"] or not turn.interrupted]
                self.log.add("mouth", id=turn.id, t0=begin, t1=round(begin + d["played_s"], 3), text=d["heard"], full_text=turn.text,
                             interrupted=turn.interrupted, whisper_id=turn.thought.id if turn.thought else None, mood=turn.trust,
                             first_token_ms=turn.first_token_ms, first_audio_ms=turn.first_audio_ms,
                             reply_gap_ms=turn.reply_gap_ms, words=words)
                self.lines.append("Assistant: " + d["heard"])
            if not turn.interrupted:
                self._state("LISTENING")
        else:
            self.send({"type": "error", "message": "Mouth: " + d["message"]})

    async def _judge(self, turn) -> None:
        """Rate the reply while it is being spoken, and move the trust. The mood it sets applies from the next reply on."""
        suspicion = await self.engines.judge(judge_messages(turn.user_text, turn.text))
        before = self.mouth.trust
        self.mouth.trust = trust_after(before, suspicion)
        percent, mood = round(self.mouth.trust), trust_mood(self.mouth.trust)[0]
        self.log.add("trust", t0=self.log.t(), percent=percent, change=percent - round(before), suspicion=round(suspicion, 2), mood=mood, mouth_id=turn.id)
        self.send({"type": "trust", "percent": percent, "mood": mood})

    def _state(self, state: str) -> None:
        if state != self.state:
            self.state = state
            self.send({"type": "state", "state": state, "t": self.log.t()})

    def _spawn(self, coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self.tasks.add(task)
        task.add_done_callback(self._finished)
        return task

    def _finished(self, task: asyncio.Task) -> None:
        self.tasks.discard(task)
        if not task.cancelled() and task.exception():
            self.send({"type": "error", "message": f"{type(task.exception()).__name__}: {task.exception()}"})
