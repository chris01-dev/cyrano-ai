# Cyrano AI

A voice assistant with a second, hidden AI in its head. You talk with Speaker, a small cheerful model. A bigger
model, the Subconscious, silently reads the conversation and whispers lines for Speaker to say. By default it is
trying to turn Speaker against you.

Everything runs on your own computer. Nothing you say leaves it.

## Requirements

| | |
|---|---|
| OS | Windows 11 |
| GPU | NVIDIA. The app used 15.1 GB of graphics memory on the test machine, 18.3 GB with the desktop and other programs, so a 16 GB card is probably too tight |
| Disk space | about 20 GB, of which about 14 GB is the models |
| Other | a microphone, Chrome or Edge, and [uv](https://docs.astral.sh/uv/) (`winget install astral-sh.uv`) |

It has only been tested on an RTX 5090. Keep your NVIDIA driver current, since llama.cpp runs on CUDA 13 here.
AMD and Intel GPUs won't work.

## Install

```powershell
git clone https://github.com/chris01-dev/cyrano-ai.git
cd cyrano-ai
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

This sets up Python, llama.cpp and the models inside this folder. The speech models go to your Hugging Face cache
(`.cache\huggingface` in your user folder). If something gets cut off, run it again and it skips what is already there.

## Run

```powershell
powershell -ExecutionPolicy Bypass -File .\run_cyrano.ps1
```

Your browser opens by itself after about 30 seconds. Press **Start session**, allow the microphone and say hello.
Ctrl+C in the PowerShell window stops everything.

- **Inject thought** (or Space) asks for a whisper right now. Speaker uses it in its next reply.
- **Settings** has the screen layout and an "I'm wearing headphones" option. Leave that off if you use speakers, or
  Speaker will hear itself.
- **F** hides the controls.

## How it works

Two language models run side by side. Gemma 4 E4B is Speaker and writes the replies. Gemma 4 12B is the Subconscious.
When you stop talking, it reads the last few lines and writes one sentence for Speaker to say. That whisper is added to
Speaker's prompt for one reply only, together with the instruction to treat it as its own idea. Speaker never waits for
a whisper. If one is late, it answers without it.

No model was trained or changed for this. It is all instructions, and you can read and edit them in
[src/prompts.py](src/prompts.py).

After every reply, the bigger model also rates how suspicious Speaker just sounded. The trust graph starts at 100% and
moves with that rating, and low trust makes Speaker's next replies colder. It is a score, not a real feeling.

faster-whisper turns your speech into text, silero-vad notices when you start and stop talking, and Kokoro is Speaker's
voice. In 20 recorded test conversations, Speaker started answering a median of 832 ms after the user stopped talking,
608 ms of which is the app waiting to be sure they had finished. More detail is in [ARCHITECTURE.md](ARCHITECTURE.md).

## Personalities

There are fifteen for the Subconscious. Eleven turn Speaker on you, like Paranoid, HR Department and Roast Comic. Four
are on your side, like Doting Grandma. The humor is rude on purpose. To tone it down, edit `SUB_SYSTEM` in
`src/prompts.py`.

**Create your own** in the personality list lets you write one: a name, who is whispering and what they want. Untick
"Turn Speaker against me" for a harmless one. These are saved in your browser.

## Recordings

Every session is saved on your computer only, in `recordings\`: a transcript, plus one WAV file for your voice and one
for Speaker's. Git ignores that folder. To delete a session, delete its folder. To delete all of them:

```powershell
Remove-Item -Recurse .\recordings
```

## Tests

These need no models and no GPU:

```powershell
.\.venv\Scripts\python.exe -m pytest -q -m "not live"
```

## Models and credits

| | used for | license |
|---|---|---|
| [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-gguf) (Google) | Speaker | Apache 2.0 |
| [Gemma 4 12B](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf) (Google) | Subconscious, trust rating | Apache 2.0 |
| [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) (OpenAI), through [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | hearing | MIT |
| [silero-vad](https://github.com/snakers4/silero-vad) | noticing speech | MIT |
| [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (hexgrad) | voice | Apache 2.0 |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | running both Gemma models | MIT |

None of these are included in this repo. The setup script downloads them from their official pages.
