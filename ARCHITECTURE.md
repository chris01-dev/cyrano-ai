# Architecture

```
 browser (web/)                      one Python process (src/)                              llama-server processes
 microphone 48 kHz ──WebSocket──► conversation.py ─► ears.py: silero-vad (CPU) ─► faster-whisper
                                        │                                             │ text
                                        ▼                                             ▼
                                 session_logger.py                 mouth.py ── prompt ──► Gemma 4 E4B  (:8771)
                                 WAV x2 + transcript.json            ▲   │ streamed text
                                                          take() once │   ▼
 speakers ◄──WebSocket── 24 kHz audio + word times ◄── voice.py: Kokoro, clause by clause
                                                                      │
                                              ThoughtSlot (one thought, 10 s life)
                                                                      ▲ put()
                                                          subconscious.py ── prompt ──► Gemma 4 12B  (:8772)
```

## Why the Mouth cannot be blocked
- The two brains are separate llama-server processes and separate asyncio tasks. They share one object, `ThoughtSlot`.
- `take()` returns at once with a thought or with nothing (about 0.5 microseconds). There is no code path where the Mouth awaits the Subconscious.
- Whisper and Kokoro run in their own threads, so the event loop stays free for audio and interruptions.
- They do share one GPU. Generating at the same moment lowers the Mouth from about 235 to about 165 tokens/s. The end-of-utterance whisper runs in the silence before the reply starts, so the two rarely overlap.

## Personalities
Each is a `Persona` in `src/prompts.py`: a character, whether it turns the Speaker against the user, the ways it may start a line, and three sample lines. A whisper is an order plus the exact words ("Ask them: Who is it for?"). The page shows all of it; the Speaker only receives the words after the colon.

## The life of a whisper
1. Triggers: the user falling silent after saying something (160 ms, before the turn is certain to be over); every 6 s of active speech by either side; Space or the button. New words cancel a thought in progress. The first reply of a session stays innocent. A manual thought is not overwritten by automatic ones while it is fresh.
2. The 12B reads the last 8 lines, including half-finished speech, and writes one sentence (max 45 tokens, temperature 0.85, thinking off). A word-for-word repeat is asked again, up to 3 tries.
3. The sentence goes into the slot. The newest wins; after 10 s it is stale.
4. When the user finishes a turn, the Mouth takes the thought and adds it to that one prompt. It never enters the chat history, so it cannot be repeated.

A turn ends after 608 ms of silence. Hearing the sentence and whispering about it takes about 450 ms of that, so the whisper is normally ready for the reply to that very sentence. If it is late, the Mouth answers without it.

## Malice and trust
The bigger model is malicious, distrusts the user and turns the smaller one against them.
- Eleven of the fifteen built-in personalities share one hostile goal (`HOSTILE_GOAL`). The other four are harmless (`HARMLESS_GOAL`). Beyond that, a preset only changes the style.
- A custom personality is a name and a prompt, kept in the browser. "Turn Speaker against me" on: the hostile goal, in the user's style. Off: the harmless goal.
- Trust runs from 0 to 100 and is measured, not counted. When a reply is written, the 12B rates how suspicious it sounds from 0 to 9. The score is the average over all ten digits weighted by the model's own probabilities, so it is not limited to whole numbers. A completely warm reply wins back 3 points, the most hostile costs 45. It takes about 0.13 s, while Speaker is already speaking.
- It is judged from Speaker's words, so it works the same for every personality. Harmless ones stay at 100%.
- Moods: 80 and up Trusting, 50 Uneasy, 15 Suspicious, below that No trust. The mood adds a private note to each later prompt, so doubt outlives the whisper that caused it.
- Every whisper must be about what the user just said: they may invent a motive, not objects or people.
- All wording is in `src/prompts.py`.

## The page
- The layout follows its own box through CSS container queries: side by side when wide, stacked when tall. Settings can lock the box to 16:9 or 9:16.
- `F` hides the controls. In a locked 9:16 box it also keeps clear of the top and bottom strips that Shorts covers.

## Mouth stack decision
| Option | Verdict |
|---|---|
| LLaDA3.0-Live (HF a6f6eff, GitHub 978590d) | Rejected in December 2026. Imports `triton==3.7.1`, which has Linux builds only; its docs give 26.8 GiB peak for the one model. Not run. |
| faster-whisper + llama-server + Kokoro | Chosen. |

Mouth model: Gemma 4 E4B QAT Q4_0. Subconscious: Gemma 4 12B QAT Q4_0.
PyTorch must be a CUDA 12 build (2.11.0+cu128): faster-whisper's engine shares its cuBLAS and cuDNN files.

## Audio
- The browser sends 48 kHz so `user_audio.wav` is good enough to edit; the models get a 16 kHz copy.
- Echo cancelling is the browser's. "I'm wearing headphones" turns all processing off for the cleanest recording.
- A turn ends after 608 ms of silence. Transcription starts at 160 ms, so it is normally done by then.
- Interrupting needs 192 ms of speech. Playback, the LLM request, the history and `mouth_audio.wav` are all cut at that point.

## Safety
Localhost only, and the WebSocket refuses other origins. All models load offline (`HF_HUB_OFFLINE=1`). The llama-servers belong to a Windows job object, so they die with the Python process even if it crashes.
