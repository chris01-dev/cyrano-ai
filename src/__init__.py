import os

# Everything runs from local files. setup.ps1 sets this to 0 once, to download the speech models.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
