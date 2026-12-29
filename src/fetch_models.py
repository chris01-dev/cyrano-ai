"""Used by setup.ps1: downloads whatever model is missing, then loads the speech models once to prove they work."""
import os

from huggingface_hub import hf_hub_download

from .config import ROOT, Config

cfg = Config()
for path, repo, name in ((cfg.mouth_model, "google/gemma-4-E4B-it-qat-q4_0-gguf", "gemma-4-E4B_q4_0-it.gguf"),
                         (cfg.sub_model, "google/gemma-4-12B-it-qat-q4_0-gguf", "gemma-4-12b-it-qat-q4_0.gguf")):
    if not os.path.exists(path):
        hf_hub_download(repo, name, local_dir=ROOT / "models")

from .ears import Whisper  # noqa: E402  (after the downloads, so a failed download is reported first)
from .voice import Kokoro  # noqa: E402

Whisper(cfg)
Kokoro(cfg)
print("Everything is in place. Start with .\\run_cyrano.ps1")
