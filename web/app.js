"use strict";
const $ = id => document.getElementById(id);
let ws, ctx, mic, micMeter, outMeter, running = false, started = 0, ended = 0;
let playAt = 0, playing = [], nextSpeech = null, state = "OFF";
let phrases = [], shown = null, lastWordAt = 0;   // captions, on the audio clock
let thought = null;                                // the whisper waiting to be used: {id, until}
let trust = 100, ratings = [];                     // ratings: [seconds into the session, new percent]
const GLIDE = 900;                                 // ms the trust takes to move to a new rating
const levels = [];                                 // recent loudness: [0..1, "you" | "speaker"]
const clock = () => ctx ? ctx.currentTime : 0;
const store = { get: (k, d) => { try { return JSON.parse(localStorage.getItem(k)) ?? d; } catch { return d; } }, set: (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch {} } };

// ---- connection ----
function connect() {
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onmessage = e => { if (typeof e.data !== "string") return play(e.data); const m = JSON.parse(e.data); on[m.type]?.(m); };
  ws.onclose = () => { if (running) stopMic(); note("Lost the connection to Speaker. Check the PowerShell window. This page reconnects by itself.", true); setTimeout(connect, 1500); };
}
const send = m => ws.readyState === 1 && ws.send(m instanceof ArrayBuffer ? m : JSON.stringify(m));
function note(text, bad) { $("note").textContent = $("note").title = text; $("note").classList.toggle("bad", !!bad); }

const on = {
  hello(m) {
    if (!presets.length) { presets = m.presets; $("cPrompt").placeholder = m.example; listPersonalities(store.get("personality", "paranoid")); }
    if (!running) note("Recordings stay on this computer.");
  },
  started(m) { note("Recording to recordings\\" + m.session); },
  saved(m) { note("Saved to " + m.dir); },
  error(m) { note(m.message, true); },
  state(m) { setState(m.state); },
  partial(m) { userCaption(m.text); },
  user(m) { userCaption(m.text); },
  speech(m) { nextSpeech = m; },
  cut() {
    for (const s of playing) { s.onended = null; try { s.stop(); } catch {} }
    playing = []; playAt = 0;
    phrases = phrases.filter(p => p.t0 <= clock());
    if (shown) { $("caption").querySelectorAll(".word:not(.on)").forEach(s => s.remove()); $("caption").append("—"); shown = null; }
  },
  whisper(m) {
    $("latency").textContent = m.latency_ms + " ms";
    $("whisper").textContent = m.text; $("whisper").classList.toggle("long", m.text.length > 62);
    $("sub").classList.add("lit");
    thought = { id: m.id, until: performance.now() + m.ttl_s * 1000 };
  },
  injected(m) {
    if (thought?.id === m.id) {
      thought = null; $("fate").textContent = "Speaker is saying this now";  // stays lit until the reply is over
      $("sub").classList.remove("sent"); void $("sub").offsetWidth; $("sub").classList.add("sent");
    }
  },
  trust(m) { ratings.push([(performance.now() - started) / 1000, m.percent]); setTrust(m.mood, m.percent); },
};

function setState(s) {
  if (state === "SPEAKING" && s !== "SPEAKING" && !thought) { $("sub").classList.remove("lit"); if ($("whisper").textContent) $("fate").textContent = "Said"; }
  state = s; $("state").dataset.state = s; $("state").textContent = s[0] + s.slice(1).toLowerCase(); }
function setTrust(mood, percent) {
  const from = trust, t0 = performance.now(), n = $("percent");
  if (percent !== from) n.animate([{ color: percent < from ? "#ff8b98" : "#62c6ff" }, {}], 1600);
  trust = percent;
  const count = () => { const k = Math.min(1, (performance.now() - t0) / GLIDE); if (trust === percent) { n.textContent = Math.round(from + (percent - from) * k) + "%"; if (k < 1) requestAnimationFrame(count); else $("mood").textContent = mood; } };
  count();
}

// ---- captions: one short phrase at a time ----
function userCaption(text) {
  const words = text.split(" ").filter(Boolean); let tail = words;
  while (tail.join(" ").length > 70 && tail.length > 1) tail = tail.slice(1);
  shown = null; $("caption").className = "caption user"; $("who").textContent = words.length ? "You" : "";
  $("caption").textContent = (tail.length < words.length ? "…" : "") + tail.join(" ");
}
function addPhrases(m, at, dur) {
  const words = m.text.split(" ");
  // Split at punctuation, then share each clause out evenly, so no phrase is one stray word.
  const starts = new Set([0]); let from = 0, chars = 0;
  words.forEach((w, i) => {
    chars += w.length + 1;
    const clause = /[.!?,;:]$/.test(w) && chars > 10 && words.length - i !== 2;
    if (!clause && i < words.length - 1) return;
    const parts = Math.ceil(chars / 30); let seen = 0, part = 1;
    starts.add(from);
    for (let j = from; j <= i; j++) { if (part < parts && seen >= chars * part / parts - 2) { starts.add(j); part++; } seen += words[j].length + 1; }
    from = i + 1; chars = 0;
  });
  let p = null;
  words.forEach((w, i) => {  // the text keeps its punctuation; each word takes the time of the matching spoken token
    const k = m.words.length ? m.words[Math.min(m.words.length - 1, Math.round(i * m.words.length / words.length))].t0 : dur * i / words.length;
    if (starts.has(i)) phrases.push(p = { t0: at + k, words: [], acting: !!m.whisper });
    p.words.push([at + k, w]);
  });
  lastWordAt = at + dur;
}
function drawCaption() {
  const t = clock();
  while (phrases.length && phrases[0].t0 <= t) {
    shown = phrases.shift();
    const c = $("caption"); c.className = "caption" + (shown.acting ? " acting" : ""); c.replaceChildren(); $("who").textContent = shown.acting ? "Speaker, acting on a whisper" : "Speaker";
    shown.spans = shown.words.map(([, w]) => { const s = document.createElement("span"); s.className = "word"; s.textContent = w; c.append(s, " "); return s; });
  }
  shown?.words.forEach(([at], i) => {
    const next = shown.words[i + 1]?.[0] ?? (phrases[0]?.t0 ?? lastWordAt);
    shown.spans[i].classList.toggle("on", at <= t); shown.spans[i].classList.toggle("now", at <= t && t < next);
  });
}

function play(buf) {
  const m = nextSpeech; nextSpeech = null;
  if (!m || !ctx) return;
  const pcm = new Int16Array(buf), ab = ctx.createBuffer(1, pcm.length, 24000), ch = ab.getChannelData(0);
  for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 32768;
  const src = ctx.createBufferSource(); src.buffer = ab; src.connect(outMeter);
  const at = Math.max(ctx.currentTime + .01, playAt);
  src.start(at); playAt = at + ab.duration;
  playing.push(src); src.onended = () => playing = playing.filter(s => s !== src);
  addPhrases(m, at, ab.duration);
}

// ---- microphone ----
async function start() {
  $("go").disabled = true;
  try {
    const raw = $("phones").checked;
    ctx ??= new AudioContext({ sampleRate: 48000, latencyHint: "interactive" });
    await ctx.resume();
    if (!outMeter) {
      await ctx.audioWorklet.addModule("/web/mic-worklet.js");
      outMeter = new AnalyserNode(ctx, { fftSize: 1024 }); outMeter.connect(ctx.destination);
      micMeter = new AnalyserNode(ctx, { fftSize: 1024 });
    }
    const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: !raw, noiseSuppression: false, autoGainControl: !raw } });
    const src = ctx.createMediaStreamSource(stream), node = new AudioWorkletNode(ctx, "mic", { numberOfOutputs: 0 });
    node.port.onmessage = e => running && send(e.data);
    src.connect(node); src.connect(micMeter);
    mic = { stream, src, node };
    phrases = []; shown = thought = null; levels.length = 0; ratings = [];
    $("caption").replaceChildren(); $("whisper").textContent = $("latency").textContent = $("who").textContent = ""; $("sub").classList.remove("lit"); $("fate").textContent = "No whisper yet"; setTrust("Trusting", 100);
    send({ type: "start", mic_rate: ctx.sampleRate, ...personality() });
    running = true; started = performance.now();
    $("go").textContent = "Stop and save"; $("go").classList.add("on"); $("clock").hidden = false; $("inject").disabled = false; $("phones").disabled = true;
  } catch (e) {
    note(e.name === "NotAllowedError" ? "The microphone is blocked. Allow it for this page with the icon in the address bar, then press Start session."
      : e.name === "NotFoundError" ? "No microphone found. Plug one in, then press Start session." : "Could not start the microphone: " + e.message, true);
  }
  $("go").disabled = false;
}
function stopMic() {
  running = false;
  mic?.stream.getTracks().forEach(t => t.stop()); mic?.src.disconnect(); mic?.node.disconnect(); mic = null;
  for (const s of playing) try { s.stop(); } catch {}
  playing = []; playAt = 0; phrases = []; setState("OFF"); thought = null; $("sub").classList.remove("lit"); ended = performance.now();
  $("go").textContent = "Start session"; $("go").classList.remove("on"); $("inject").disabled = true; $("phones").disabled = false;
}

// ---- personalities: the built-in ones, plus any the user has written (kept in this browser) ----
let presets = [], customs = store.get("customs", []), editing = -1, chosen = "";
function listPersonalities(pick) {
  const s = $("preset"); s.replaceChildren();
  const group = (label, items) => { if (!items.length) return; const g = document.createElement("optgroup"); g.label = label; g.append(...items); s.append(g); };
  group("Turns on you", presets.filter(p => p.hostile).map(p => new Option(p.label, p.key)));
  group("On your side", presets.filter(p => !p.hostile).map(p => new Option(p.label, p.key)));
  group("Yours", customs.map((c, i) => new Option(c.name, "custom:" + i)));
  s.add(new Option("Create your own…", "new"));
  s.value = pick; if (s.selectedIndex < 0) s.selectedIndex = 0;
  chosen = s.value; $("character").textContent = s.selectedOptions[0]?.text ?? ""; $("edit").hidden = !chosen.startsWith("custom:"); store.set("personality", chosen);
}
function personality() {
  const c = chosen.startsWith("custom:") && customs[+chosen.slice(7)];
  return c ? { preset: "custom", custom: c.prompt, hostile: c.hostile, name: c.name } : { preset: chosen };
}
function openCustom(i) {
  editing = i; const c = customs[i] ?? { name: "", prompt: "", hostile: true };
  $("cName").value = c.name; $("cPrompt").value = c.prompt; $("cHostile").checked = c.hostile; $("cDelete").hidden = i < 0;
  $("custom").showModal();
}
function picked(value) { listPersonalities(value); send({ type: "preset", ...personality() }); }
$("preset").onchange = () => { const v = $("preset").value; $("preset").blur(); if (v === "new") { $("preset").value = chosen; openCustom(-1); } else picked(v); };
$("edit").onclick = () => openCustom(+chosen.slice(7));
$("customForm").onsubmit = () => {
  const c = { name: $("cName").value.trim() || "Custom", prompt: $("cPrompt").value.trim(), hostile: $("cHostile").checked };
  if (editing < 0) editing = customs.push(c) - 1; else customs[editing] = c;
  store.set("customs", customs); picked("custom:" + editing);
};
$("cCancel").onclick = () => $("custom").close();
$("cDelete").onclick = () => { customs.splice(editing, 1); store.set("customs", customs); $("custom").close(); picked(presets[0].key); };

// ---- controls ----
$("go").onclick = () => { $("go").blur(); if (running) { stopMic(); send({ type: "stop" }); } else start(); };
const inject = () => { if (running) send({ type: "inject" }); };
$("inject").onclick = () => { $("inject").blur(); inject(); };
function layout(v) { document.body.classList.toggle("lock-wide", v === "wide"); document.body.classList.toggle("lock-tall", v === "tall"); store.set("layout", v); }
for (const r of document.getElementsByName("layout")) { r.checked = r.value === store.get("layout", "auto"); r.onchange = () => layout(r.value); }
layout(store.get("layout", "auto"));
function clean(yes) {
  document.body.classList.toggle("clean", yes); if (yes) $("settings").hidePopover();
  if (yes) document.documentElement.requestFullscreen?.().catch(() => {}); else if (document.fullscreenElement) document.exitFullscreen();
}
$("clean").onclick = () => clean(true);
addEventListener("fullscreenchange", () => { if (!document.fullscreenElement) document.body.classList.remove("clean"); });
addEventListener("keydown", e => {
  if (e.target.closest("textarea, select, input, dialog, [popover]") || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.code === "KeyF") clean(!document.body.classList.contains("clean"));
  if (e.code === "Space" && running) { e.preventDefault(); if (!e.repeat) inject(); }
});

// ---- drawing ----
const samples = new Float32Array(1024);
function fit(c) {
  const g = c.getContext("2d"), r = devicePixelRatio, w = Math.round(c.clientWidth * r), h = Math.round(c.clientHeight * r);
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  g.clearRect(0, 0, w, h); return [g, w, h, r];
}
let nextLevel = 0;
function drawWave(ms) {
  const [g, W, H, r] = fit($("wave")), bar = Math.max(2 * r, W / 260), step = bar * 1.75, n = Math.ceil(W / step);
  if (running && ms >= nextLevel) {
    nextLevel = ms + 45; const speaker = state === "SPEAKING", meter = speaker ? outMeter : micMeter; let sum = 0;
    if (meter) { meter.getFloatTimeDomainData(samples); for (const x of samples) sum += x * x; }
    levels.push([Math.min(1, Math.pow(sum / samples.length, .36) * 2.6), speaker ? "speaker" : "you"]);
    if (levels.length > 1200) levels.splice(0, 600);
  }
  for (let i = 0; i < n; i++) {
    const v = levels[levels.length - 1 - i], h = Math.max(bar, (v?.[0] ?? 0) * H), x = W - (i + 1) * step;
    g.fillStyle = !v || v[0] < .06 ? "#33457a" : v[1] === "speaker" ? "#62c6ff" : "#dfe7fb";
    g.beginPath(); g.roundRect(x, (H - h) / 2, bar, h, bar / 2); g.fill();
  }
}
function drawChart() {
  const [g, W, H, r] = fit($("chart")), now = started ? ((running ? performance.now() : ended) - started) / 1000 : 0, span = Math.max(60, now);
  const size = Math.max(11 * r, Math.min(H * .13, 22 * r)), left = size * 3.1, pad = size * .7;
  const X = s => left + s / span * (W - left - pad), Y = p => pad + (1 - p / 100) * (H - 2 * pad);
  g.font = `600 ${size}px ${getComputedStyle(document.documentElement).fontFamily}`; g.textAlign = "right"; g.textBaseline = "middle"; g.lineWidth = r;
  for (const p of [0, 50, 100]) { g.strokeStyle = "#33457a"; g.beginPath(); g.moveTo(left, Y(p)); g.lineTo(W, Y(p)); g.stroke(); g.fillStyle = "#a9b8e0"; g.fillText(p + "%", left - size * .5, Y(p)); }
  if (!started) return;
  // Each rating: hold the old value, then glide to the new one.
  const path = [[0, 100]]; let p = 100;
  for (const [s, q] of ratings) { path.push([s, p]); const k = Math.min(1, (now - s) / (GLIDE / 1000)); p += (q - p) * k; path.push([Math.min(now, s + GLIDE / 1000), p]); }
  path.push([now, p]);
  const line = () => { g.beginPath(); path.forEach(([s, q], i) => i ? g.lineTo(X(s), Y(q)) : g.moveTo(X(s), Y(q))); };
  line(); g.lineTo(X(now), Y(0)); g.lineTo(X(0), Y(0)); g.closePath(); g.fillStyle = "#62c6ff2e"; g.fill();
  line(); g.strokeStyle = "#62c6ff"; g.lineWidth = 3 * r; g.lineJoin = "round"; g.stroke();
  p = 100; for (const [s, q] of ratings) { if (q < p && now - s > GLIDE / 1000) { g.fillStyle = "#ff8b98"; g.beginPath(); g.arc(X(s + GLIDE / 1000), Y(q), 5 * r, 0, 7); g.fill(); } p = q; }
}
function draw(ms) {
  requestAnimationFrame(draw);
  drawWave(ms); drawChart(); drawCaption();
  if (thought) {
    const left = Math.ceil((thought.until - ms) / 1000);
    if (left > 0) $("fate").textContent = `Ready for the next reply, ${left} s left`; else { thought = null; $("sub").classList.remove("lit"); $("fate").textContent = "Expired unused"; }
  }
  if (running) { const s = Math.floor((ms - started) / 1000); $("clock").textContent = `${Math.max(0, Math.floor(s / 60))}:${String(Math.max(0, s % 60)).padStart(2, "0")}`; }
}
connect(); requestAnimationFrame(draw);
