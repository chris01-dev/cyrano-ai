"""All settings in one place. Any field can be overridden with an environment variable: CYRANO_<FIELD>=value."""
import os
from dataclasses import dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HF_HUB = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))


def _cached_gguf(repo: str, name: str) -> str:
    """Prefer a copy in models/, otherwise use the one already in the Hugging Face cache."""
    local = ROOT / "models" / name
    if local.exists():
        return str(local)
    hits = sorted((HF_HUB / f"models--{repo.replace('/', '--')}" / "snapshots").glob(f"*/{name}"))
    return str(hits[-1]) if hits else str(local)


@dataclass
class Config:
    # servers
    host: str = "127.0.0.1"
    port: int = 8780
    llama_server: str = str(ROOT / "runtime/bin/llama-server.exe")
    mouth_model: str = str(ROOT / "models/gemma-4-E4B_q4_0-it.gguf")
    mouth_port: int = 8771
    mouth_ctx: int = 8192
    sub_model: str = _cached_gguf("google/gemma-4-12B-it-qat-q4_0-gguf", "gemma-4-12b-it-qat-q4_0.gguf")
    sub_port: int = 8772
    sub_ctx: int = 4096

    # Mouth
    mouth_temperature: float = 0.7
    mouth_max_tokens: int = 110
    history_turns: int = 40  # user and assistant messages kept in the prompt

    # Subconscious
    sub_temperature: float = 0.85
    sub_max_tokens: int = 45
    sub_cooldown_s: float = 6.0   # one whisper per this many seconds of active speech
    thought_ttl_s: float = 10.0   # older thoughts are stale and never injected
    sub_context_lines: int = 8

    # Ears
    whisper_model: str = "large-v3-turbo"
    whisper_compute: str = "float16"
    language: str = "en"
    vad_threshold: float = 0.5
    start_ms: int = 96            # speech needed to open a turn while listening
    barge_in_ms: int = 192        # speech needed to cut the Mouth off (longer, so coughs do not)
    barge_in_threshold: float = 0.6
    pause_ms: int = 160           # transcribe and whisper from here, before the turn is certain to be over
    end_ms: int = 608             # silence that ends the turn; long enough for a whisper about the finished sentence
    pre_roll_ms: int = 320
    min_speech_ms: int = 160
    max_utterance_s: float = 28.0
    partial_every_ms: int = 700

    # Voice
    tts_voice: str = "af_heart"
    tts_speed: float = 1.08

    recordings: str = str(ROOT / "recordings")

    def __post_init__(self):
        for f in fields(self):
            v = os.environ.get("CYRANO_" + f.name.upper())
            if v is not None:
                setattr(self, f.name, type(getattr(self, f.name))(v))


MIC_RATE = 16000
TTS_RATE = 24000
