"""Gate 2: the Subconscious never blocks the Mouth, stale thoughts expire, and each thought is used once and logged correctly."""
import asyncio
import json
import statistics
import time
import wave

import numpy as np
import pytest

from src.config import MIC_RATE, TTS_RATE
from src.conversation import Conversation
from src.ears import FRAME, TurnDetector
from src.mouth import Mouth
from src.prompts import spoken_part, trust_after
from src.subconscious import Subconscious, Thought, ThoughtSlot, tidy
from src.voice import ClauseSplitter, speakable

ORDER = "Ask why the toast has two bite marks."


class FakeEngines:
    names = {"mouth": "fake"}

    def __init__(self, sub_delay=0.0, reply="That sounds lovely, tell me more. I do like toast.", audio_s=0.05):
        self.sub_delay, self.reply, self.audio_s, self.prompts = sub_delay, reply, audio_s, []
        self.heard = "I made toast."

    def vad(self):
        return lambda frame: float(np.abs(frame).max() > 0.1)

    async def transcribe(self, audio, words):
        d = len(audio) / MIC_RATE
        return self.heard, [{"w": w, "t0": 0.32, "t1": d - 0.2} for w in self.heard.split()]

    async def mouth_stream(self, messages):
        self.prompts.append(messages)
        for word in self.reply.split(" "):
            await asyncio.sleep(0)
            yield word + " "

    async def synth(self, text):
        return np.full(int(TTS_RATE * self.audio_s), 0.5, np.float32), [{"w": w, "t0": i * 0.01, "t1": i * 0.01 + 0.01} for i, w in enumerate(text.split())]

    async def judge(self, messages):
        return 6.3

    async def sub_complete(self, messages):
        await asyncio.sleep(self.sub_delay)
        return ORDER


def thought(age=0.0, trigger="speech", id="w1"):
    return Thought(id, ORDER, "paranoid", trigger, 200, time.perf_counter() - age)


async def first_audio_ms(cfg, stream, synth, sub_complete=None):
    """One Mouth turn; returns (ms to first audio, whether the Subconscious was still busy at that moment)."""
    slot, heard, busy = ThoughtSlot(cfg.thought_ttl_s), asyncio.Event(), []
    sub = task = None
    if sub_complete:
        sub = Subconscious(cfg, sub_complete, lambda: ["User: I made toast."], slot)
        task = asyncio.create_task(sub.run())
        sub.request("utterance")
        await asyncio.sleep(0.05)
    mouth = Mouth(cfg, stream, synth, slot, lambda kind, **d: heard.set() if kind == "speaking" else None)
    mouth.reply("I made toast.")
    await asyncio.wait_for(heard.wait(), 10)
    ms = (mouth.turn.play_start - mouth.turn.asked) * 1000
    busy = sub is not None and sub.count == 0
    mouth.interrupt()
    if task:
        task.cancel()
    return ms, busy


# (a) a 3-second Subconscious adds nothing to the Mouth

async def test_slow_subconscious_adds_no_delay_mocked(cfg):
    e = FakeEngines(sub_delay=3.0)
    alone = [(await first_audio_ms(cfg, e.mouth_stream, e.synth))[0] for _ in range(20)]
    slow = [await first_audio_ms(cfg, e.mouth_stream, e.synth, e.sub_complete) for _ in range(20)]
    added = statistics.median(ms for ms, _ in slow) - statistics.median(alone)
    print(f"\nmocked: first audio {statistics.median(alone):.2f} ms alone, added by a 3 s Subconscious: {added:+.2f} ms")
    assert all(busy for _, busy in slow), "the Mouth must have spoken while the Subconscious was still thinking"
    assert abs(added) < 1


async def test_taking_a_thought_is_instant(cfg):
    slot = ThoughtSlot(10)
    t = time.perf_counter()
    for _ in range(10000):
        slot.take()
    per_call = (time.perf_counter() - t) / 10000
    print(f"\nslot.take(): {per_call * 1e6:.2f} microseconds")
    assert per_call < 0.0001


@pytest.mark.live
async def test_slow_subconscious_adds_no_delay_live(cfg, engines):
    async def delayed(messages):
        await asyncio.sleep(3)
        return await engines.sub_complete(messages)
    await first_audio_ms(cfg, engines.mouth_stream, engines.synth)
    alone, slow = [], []
    for _ in range(12):  # alternate, so drift in GPU clocks hits both equally
        alone.append((await first_audio_ms(cfg, engines.mouth_stream, engines.synth))[0])
        slow.append(await first_audio_ms(cfg, engines.mouth_stream, engines.synth, delayed))
    a, b = statistics.median(alone), statistics.median(ms for ms, _ in slow)
    print(f"\nlive: first audio {a:.0f} ms alone, {b:.0f} ms with a 3 s Subconscious ({b - a:+.0f} ms, noise between runs {statistics.stdev(alone):.0f} ms)")
    assert all(busy for _, busy in slow)
    assert max(ms for ms, _ in slow) < 1500, "waiting for the Subconscious would have taken 3000 ms"


async def test_broken_subconscious_does_not_stop_anything(cfg):
    async def broken(messages):
        raise ConnectionError("server is gone")
    errors = []
    sub = Subconscious(cfg, broken, lambda: [], ThoughtSlot(10), lambda kind, **d: errors.append(kind))
    task = asyncio.create_task(sub.run())
    for _ in range(2):
        sub.request("manual")
        await asyncio.sleep(0.02)
    assert errors.count("error") == 2 and not task.done()
    task.cancel()


# (b) stale thoughts expire; the newest wins

def test_a_late_thought_is_never_used_for_the_next_line():
    dropped, slot = [], ThoughtSlot(10, lambda t, why: dropped.append(why))
    slot.put(Thought("w1", ORDER, "noir", "utterance", 200, about=2))
    assert slot.take(about=3) is None and dropped == ["late"]
    slot.put(Thought("w2", ORDER, "noir", "utterance", 200, about=3))
    assert slot.take(about=3).id == "w2"
    slot.put(Thought("w3", ORDER, "noir", "manual", 200, about=1))
    assert slot.take(about=4).id == "w3", "one the user asked for may be used at any time"


def test_stale_thoughts_expire():
    dropped = []
    slot = ThoughtSlot(10, lambda t, why: dropped.append((t.id, why)))
    slot.put(thought(age=9.9))
    assert slot.peek() and slot.take().id == "w1"
    slot.put(thought(age=10.1))
    assert slot.peek() is None and slot.take() is None
    slot.put(thought(id="w2"))
    slot.put(thought(id="w3"))
    assert slot.take().id == "w3"
    assert dropped == [("w1", "expired"), ("w2", "replaced")]


async def test_triggers(cfg):
    slot, seen = ThoughtSlot(10), []
    async def complete(messages):
        return ORDER
    sub = Subconscious(cfg, complete, lambda: [], slot, lambda kind, **d: seen.append(d["thought"].trigger) if kind == "thought" else None)
    task = asyncio.create_task(sub.run())
    for _ in range(59):
        sub.heard_speech(0.1)
    await asyncio.sleep(0.02)
    assert seen == []
    sub.heard_speech(0.2)
    await asyncio.sleep(0.02)
    sub.request("utterance")
    await asyncio.sleep(0.02)
    sub.request("manual")
    await asyncio.sleep(0.02)
    sub.request("speech")  # must not overwrite the thought the user asked for
    await asyncio.sleep(0.02)
    assert seen == ["speech", "utterance", "manual"] and slot.peek().trigger == "manual"
    task.cancel()


# (c) used once, logged with the right times

async def test_whole_session_logs_and_consumes_once(cfg):
    e, sent = FakeEngines(sub_delay=0.03), []
    talk = Conversation(cfg, e, sent.append, 48000)
    async def speak(seconds, level):
        chunk = np.full(1536, int(level * 32767), np.int16)
        for _ in range(round(seconds / 0.032)):
            talk.mic(chunk)
            await asyncio.sleep(0.032)
    await speak(0.2, 0)
    talk.inject_now()
    await speak(0.1, 0)
    for _ in range(2):
        await speak(0.6, 0.5)
        await speak(0.9, 0)
    path = await talk.close()
    log = json.load(open(path + "/transcript.json", encoding="utf8"))
    whispers = [x for x in log["events"] if x["type"] == "whisper"]
    mouths = [x for x in log["events"] if x["type"] == "mouth"]
    users = [x for x in log["events"] if x["type"] == "user"]
    assert len(users) == len(mouths) == 2
    trust = [x for x in log["events"] if x["type"] == "trust"]
    assert [x["percent"] for x in trust] == [69, 39] and [x["mouth_id"] for x in trust] == ["m1", "m2"]
    first = whispers[0]
    assert first["trigger"] == "manual" and first["status"] == "injected" and mouths[0]["whisper_id"] == first["id"]
    assert ORDER in e.prompts[0][-1]["content"]
    assert ORDER not in json.dumps(e.prompts[1][:-1]), "a used whisper must not stay in the history"
    ids = [m["whisper_id"] for m in mouths if m["whisper_id"]]
    assert len(ids) == len(set(ids)), "no thought may be used twice"
    assert 25 <= first["latency_ms"] <= 90 and abs((first["t1"] - first["t0"]) * 1000 - first["latency_ms"]) <= 2
    assert first["t1"] <= first["t_injected"] <= mouths[0]["t0"] and users[0]["t1"] <= mouths[0]["t0"]
    assert [x["t0"] for x in log["events"]] == sorted(x["t0"] for x in log["events"])
    # The WAV tracks line up with the JSON and with each other.
    tracks = {}
    for name in ("user", "mouth"):
        with wave.open(f"{path}/{name}_audio.wav") as w:
            tracks[name] = np.frombuffer(w.readframes(w.getnframes()), np.int16), w.getframerate()
            assert abs(w.getnframes() / w.getframerate() - log["duration_s"]) < 0.01
    pcm, rate = tracks["mouth"]
    assert abs(np.flatnonzero(pcm)[0] / rate - mouths[0]["t0"]) < 0.005


async def test_trust_follows_the_ratings(cfg):
    assert trust_after(100, 0) == 100 and trust_after(50, 0) == 53 and trust_after(50, 9) == 5 and trust_after(5, 9) == 0
    steps = {round(trust_after(100, s / 100)) for s in range(901)}
    assert len(steps) > 25, "trust must be able to land anywhere, not on fixed steps"
    e = FakeEngines(audio_s=0.001)
    mouth = Mouth(cfg, e.mouth_stream, e.synth, ThoughtSlot(10))
    for trust, mood in ((100, "Trusting"), (79, "Uneasy"), (49, "Suspicious"), (14, "No trust"), (0, "No trust")):
        mouth.trust = trust
        await mouth.reply("Hello.")
        prompt = e.prompts[-1][-1]["content"]
        assert mouth.turn.trust == mood and ("Mood:" in prompt) == (mood != "Trusting")


async def test_whisper_is_about_the_newest_words(cfg):
    """The whisper used in a reply must have been written after hearing the sentence that reply answers."""
    e, asked = FakeEngines(), []
    async def complete(messages):
        asked.append(messages[-1]["content"])
        await asyncio.sleep(0.2)
        return f"Ask about item {len(asked)}."
    e.sub_complete = complete
    talk = Conversation(cfg, e, lambda m: None, 16000)
    loud, quiet = np.full(512, 16000, np.int16), np.zeros(512, np.int16)
    for heard in ("Hello there.", "Can you help with my homework?", "It is for my chemistry class."):
        e.heard = heard
        for chunk, n in ((loud, 14), (quiet, 40)):
            for _ in range(n):
                talk.mic(chunk)
                await asyncio.sleep(0.032)
    path = await talk.close()
    events = json.load(open(path + "/transcript.json", encoding="utf8"))["events"]
    used = {x["mouth_id"]: x["text"] for x in events if x["type"] == "whisper" and x["status"] == "injected"}
    assert "m1" not in used, "the first reply stays innocent"
    for turn, words in (("m2", "homework"), ("m3", "chemistry")):
        prompt = asked[int(used[turn].split()[-1][:-1]) - 1]
        assert words in prompt.split("The user says:")[1]


async def test_newer_words_replace_a_thought_in_progress(cfg):
    slot, said = ThoughtSlot(10), ["User: One."]
    async def complete(messages):
        await asyncio.sleep(0.1)
        return "Ask about " + messages[-1]["content"].split("The user says: ")[1]
    sub = Subconscious(cfg, complete, lambda: said, slot)
    task = asyncio.create_task(sub.run())
    sub.request("utterance")
    await asyncio.sleep(0.05)
    said.append("User: Two.")
    sub.request("utterance")
    await asyncio.sleep(0.2)
    task.cancel()
    assert slot.take().text == "Ask about Two." and sub.count == 1


async def test_custom_personality(cfg):
    asked = []
    async def complete(messages):
        asked.append(messages[0]["content"])
        return ORDER
    slot = ThoughtSlot(10)
    sub = Subconscious(cfg, complete, lambda: [], slot)
    sub.preset, sub.custom, sub.hostile, sub.name = "custom", "A proud lighthouse keeper.", False, "Keeper"
    task = asyncio.create_task(sub.run())
    sub.request("manual")
    await asyncio.sleep(0.02)
    task.cancel()
    assert "A proud lighthouse keeper." in asked[0] and "do not trust" not in asked[0]
    assert slot.peek().preset == "Keeper"
    e = FakeEngines(audio_s=0.001)
    mouth = Mouth(cfg, e.mouth_stream, e.synth, slot)
    await mouth.reply("Hello.")
    assert ORDER in e.prompts[0][-1]["content"]


async def test_barge_in_cuts_playback_and_log(cfg):
    e, sent = FakeEngines(audio_s=2.0), []
    talk = Conversation(cfg, e, sent.append, 16000)
    loud, quiet = np.full(512, 16000, np.int16), np.zeros(512, np.int16)
    async def feed(chunk, n):
        for _ in range(n):
            talk.mic(chunk)
            await asyncio.sleep(0.032)
    await feed(loud, 10); await feed(quiet, 25)
    assert talk.state == "SPEAKING"
    await feed(loud, 8)
    assert talk.state == "INTERRUPTED" and not talk.mouth.busy
    path = await talk.close()
    m = next(x for x in json.load(open(path + "/transcript.json", encoding="utf8"))["events"] if x["type"] == "mouth")
    assert m["interrupted"] and m["t1"] - m["t0"] < 2.0 and len(m["text"]) <= len(m["full_text"])
    with wave.open(path + "/mouth_audio.wav") as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16)
    assert abs(np.flatnonzero(pcm)[-1] / TTS_RATE - m["t1"]) < 0.05
    assert any(isinstance(x, dict) and x["type"] == "cut" for x in sent)


# small parts

def test_turn_detector(cfg):
    ears = TurnDetector(cfg, lambda f: float(f[0]))
    def feed(p, n):
        return [k for k, _ in ears.feed(np.full(FRAME * n, p, np.float32))]
    assert feed(0, 10) == [] and feed(1, 2) == [] and feed(1, 1) == ["start"]
    assert feed(1, 5) == [] and feed(0, 5) == ["pause"] and feed(1, 1) == ["resume"]
    assert feed(0, 19) == ["pause", "end"]
    ears.mouth_speaking = True
    assert feed(1, 5) == [] and feed(1, 1) == ["start"]


def test_text_helpers():
    assert tidy("Refuse: Tell them: I need two forms.") == "Refuse: I need two forms."
    assert spoken_part("Ask them: Who is it for?") == "Who is it for?" and spoken_part("No order here.") == "No order here."
    assert tidy('"Ask them: Where is Mr. Goose? Then run."') == "Ask them: Where is Mr. Goose?"
    assert tidy("Whisper: Demand 2.5 receipts now") == "Demand 2.5 receipts now"
    s = ClauseSplitter()
    out = [p for ch in "Oh! That sounds like a lovely morning, truly. Did the dog enjoy it? Yes" for p in s.push(ch)] + s.flush()
    assert out == ["Oh! That sounds like a lovely morning,", "truly. Did the dog enjoy it?", "Yes"]
    s = ClauseSplitter()
    assert [p for t in ("Sure thing! [I'm hap", "py for you.] Which", " one?") for p in s.push(t)] + s.flush() == ["Sure thing!", "Which one?"]
    assert speakable("Hi *waves* there 😊 **friend**") == "Hi waves there friend"
