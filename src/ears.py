"""Hearing: silero-vad decides when someone is speaking, faster-whisper turns it into text."""
import ctypes
from collections import deque
from pathlib import Path

import numpy as np

from .config import MIC_RATE, Config

FRAME = 512  # samples per VAD step at 16 kHz (32 ms)
FRAME_MS = FRAME * 1000 // MIC_RATE


class TurnDetector:
    """Feed microphone audio in, get turn events out. `prob` maps one 512-sample frame to a speech probability.

    Events: ("start", None)       someone began speaking
            ("partial", audio)    still speaking, audio so far
            ("pause", audio)      a short silence: worth transcribing now in case the turn is over
            ("resume", None)      it was not over
            ("end", audio)        the turn is over
            ("discard", None)     too short to be speech
    """

    def __init__(self, cfg: Config, prob):
        self.cfg, self.prob = cfg, prob
        self.rest = np.zeros(0, np.float32)
        self.pre = deque(maxlen=max(1, cfg.pre_roll_ms // FRAME_MS))
        self.mouth_speaking = False  # set by the engine: raises the bar for interrupting
        self._reset()

    def _reset(self):
        self.active = False
        self.frames: list[np.ndarray] = []
        self.run_ms = self.silence_ms = self.voiced_ms = self.since_partial = 0
        self.paused = False

    def feed(self, audio: np.ndarray) -> list[tuple[str, np.ndarray | None]]:
        audio = np.concatenate([self.rest, audio])
        n = len(audio) // FRAME
        self.rest = audio[n * FRAME:]
        out = []
        for i in range(n):
            self._step(audio[i * FRAME:(i + 1) * FRAME], out)
        return out

    def _step(self, frame, out):
        c, p = self.cfg, self.prob(frame)
        if not self.active:
            self.pre.append(frame)
            need, level = (c.barge_in_ms, c.barge_in_threshold) if self.mouth_speaking else (c.start_ms, c.vad_threshold)
            self.run_ms = self.run_ms + FRAME_MS if p >= level else 0
            if self.run_ms >= need:
                self.active, self.voiced_ms = True, self.run_ms
                self.frames = list(self.pre)
                self.pre.clear()
                out.append(("start", None))
            return
        self.frames.append(frame)
        self.since_partial += FRAME_MS
        if p >= c.vad_threshold - (0 if self.paused else 0.15):  # hysteresis: easier to stay in speech than to restart it
            self.voiced_ms += FRAME_MS
            self.silence_ms = 0
            if self.paused:
                self.paused = False
                out.append(("resume", None))
        else:
            self.silence_ms += FRAME_MS
        if self.silence_ms >= c.end_ms or len(self.frames) * FRAME_MS >= c.max_utterance_s * 1000:
            out.append(("end", np.concatenate(self.frames)) if self.voiced_ms >= c.min_speech_ms else ("discard", None))
            self._reset()
        elif self.silence_ms >= c.pause_ms and not self.paused:
            self.paused = True
            out.append(("pause", np.concatenate(self.frames)))
        elif self.since_partial >= c.partial_every_ms and not self.paused:
            self.since_partial = 0
            out.append(("partial", np.concatenate(self.frames)))


def silero_prob():
    """A fresh silero-vad (it is stateful, so one per connection). Runs on the CPU in well under 1 ms a frame."""
    import torch
    from silero_vad import load_silero_vad
    model = load_silero_vad(onnx=True)
    return lambda frame: float(model(torch.from_numpy(frame), MIC_RATE))


class Whisper:
    def __init__(self, cfg: Config):
        # CTranslate2 opens cuBLAS and cuDNN by bare name. Load PyTorch's copies first, so both libraries share one set.
        import torch
        for dll in sorted((Path(torch.__file__).parent / "lib").glob("cu*64_*.dll")):
            if dll.name.startswith(("cublas", "cudnn")):
                ctypes.WinDLL(str(dll))
        from faster_whisper import WhisperModel
        self.language = cfg.language
        self.model = WhisperModel(cfg.whisper_model, device="cuda", compute_type=cfg.whisper_compute)
        self.transcribe(np.zeros(MIC_RATE, np.float32))

    def transcribe(self, audio: np.ndarray, words: bool = False) -> tuple[str, list[dict]]:
        segments, _ = self.model.transcribe(audio, language=self.language, beam_size=1, temperature=0.0,
                                            condition_on_previous_text=False, without_timestamps=not words,
                                            word_timestamps=words)
        text, stamps = [], []
        for s in segments:
            if s.no_speech_prob > 0.6 and s.avg_logprob < -0.8:
                continue
            text.append(s.text.strip())
            stamps += [{"w": w.word.strip(), "t0": round(float(w.start), 3), "t1": round(float(w.end), 3)} for w in s.words or []]
        return " ".join(text).strip(), stamps
