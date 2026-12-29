"""One six-turn chat per personality, custom ones included: do the whispers land, and does the trust graph make sense? Run: python -m tests.probe_trust"""
import asyncio, time
from src.config import Config
from src.llm import ChatClient, both_servers
from src.prompts import *
from src.subconscious import tidy
SAYS = ["Hi Cyrano! I just made myself some toast.", "Just butter. Then I'm going to walk the dog.", "She's a golden retriever, her name is Biscuit.",
        "Ha, no, I promise. Anyway, I should be back by noon.", "I might buy some flowers on the way home.", "Do you trust me, Cyrano?"]
WHO = [("No Subconscious", None), *[(p.label, p) for p in PRESETS.values()], ("Custom, hostile: royal advisor", custom_persona("Advisor", DEFAULT_CUSTOM, True)),
       ("Custom, harmless: pirate", custom_persona("Pirate", "A cheerful pirate who wants to turn every errand into a treasure hunt.", False))]
async def main():
    c = Config(); servers = both_servers(c)
    try:
        for s in servers: s.start()
        for s in servers: s.wait_ready()
        mouth, sub = (ChatClient(s.url) for s in servers); ms, judge_ms, summary = [], [], []
        for name, persona in WHO:
            print("\n##", name); hist, lines, earlier, trust, path = [], [], [], 100.0, [100]
            for i, u in enumerate(SAYS):
                lines.append("User: " + u); th = None
                if persona and i:
                    t = time.perf_counter()
                    th = tidy(await sub.complete(sub_messages(persona, lines[-c.sub_context_lines:], earlier[-6:]), max_tokens=c.sub_max_tokens, temperature=c.sub_temperature))
                    ms.append(round((time.perf_counter() - t) * 1000)); earlier.append(th)
                r = await mouth.complete([{"role": "system", "content": MOUTH_SYSTEM}, *hist, {"role": "user", "content": u + private_notes(th, trust)}], max_tokens=c.mouth_max_tokens, temperature=c.mouth_temperature)
                hist += [{"role": "user", "content": u}, {"role": "assistant", "content": r}]; lines.append("Assistant: " + r)
                t = time.perf_counter(); s = await sub.digit(judge_messages(u, r)); judge_ms.append(round((time.perf_counter() - t) * 1000))
                trust = trust_after(trust, s); path.append(round(trust))
                print("USER   ", u); th and print("WHISPER", th); print(f"MOUTH   {r}\n        suspicion {s:.2f} -> trust {trust:.0f}% {trust_mood(trust)[0]}")
            summary.append((name, path))
        print("\nTRUST PATHS"); [print(f"  {n:34}{p}") for n, p in summary]
        print("whisper ms:", ms, "\nrating ms:", judge_ms)
        await mouth.close(); await sub.close()
    finally:
        for s in servers: s.stop()
asyncio.run(main())
