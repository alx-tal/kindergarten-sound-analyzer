"use strict";
/* Recording review dashboard. Data comes from analyze.py via server.py. */

const $ = (s, el = document) => el.querySelector(s);
const SEV_RANK = { high: 2, med: 1, low: 0 };
const SEV_LABEL = { high: "High", med: "Medium", low: "Low" };
const LANE_SIGNAL = { hit: "impact_max", shout: "shout", cry: "cry", scream: "scream" };
let LANES = [];       // one per category in analysis.json
const STATUS = { confirmed: "Confirmed", unsure: "Unsure", false: "False alarm" };

let A;                // analysis.json
let peaks;            // Uint8Array, dB*3+240 per peaks_hop
let spec = null;      // {levels: [{hop, data: Uint8Array}], bins, fmin, fmax}
let review = {};      // id -> {status, note, t}
let startMs;          // epoch ms at t=0
let dur;
let view = { t0: 0, t1: 1 };
let selected = null;  // flag id
const filt = { cats: new Set(), sevs: new Set(["high", "med", "low"]), hideFalse: true, sort: "time" };
const audio = $("#audio");

// ------------------------------------------------------------------ time helpers
const pad = n => String(n).padStart(2, "0");
function clock(t, secs = true) {
  const d = new Date(startMs + t * 1000);
  return `${pad(d.getHours())}:${pad(d.getMinutes())}` + (secs ? `:${pad(d.getSeconds())}` : "");
}
function offs(t) {
  t = Math.max(0, Math.round(t));
  const h = Math.floor(t / 3600), m = Math.floor(t / 60) % 60, s = t % 60;
  return h ? `${h}:${pad(m)}:${pad(s)}` : `${m}:${pad(s)}`;
}
function fmtDur(s) {
  s = Math.round(s);
  if (s < 60) return `${s}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m ${pad(s % 60)}s`;
  return `${Math.floor(s / 3600)}h ${pad(Math.floor(s / 60) % 60)}m`;
}
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
// English sentence with quoted Hebrew phrases: isolate each phrase so bidi doesn't reorder them
function reasonEl(tag, cls, reason, doc = document) {
  const e = doc.createElement(tag);
  if (cls) e.className = cls;
  reason.split(/(“[^”]*”)/).forEach(part => {
    if (part.startsWith("“")) { const b = doc.createElement("bdi"); b.textContent = part.slice(1, -1); e.append("“", b, "”"); }
    else e.append(part);
  });
  return e;
}
function evidenceText(ev) {
  const out = [];
  if (ev.duration_s != null) out.push(`duration ${fmtDur(ev.duration_s)}`);
  if (ev.spike_db != null) out.push(`loudness jump +${ev.spike_db} dB`);
  if (ev.impact_score != null) out.push(`hit-sound score ${Math.round(ev.impact_score * 100)}%` + (ev.classifier === false ? " (not classified; sudden loudness)" : ""));
  if (ev.peak != null) out.push(`detector peak ${Math.round(ev.peak * 100)}%`);
  if (ev.adult_voice_frac != null) out.push(`adult voice ${Math.round(ev.adult_voice_frac * 100)}% of the time`);
  if (ev.fuzzy) out.push(`approximate match`);
  return `Rule: ${ev.rule.replace(/_/g, " ")}` + (out.length ? " · " + out.join(" · ") : "");
}

// ------------------------------------------------------------------ load
async function load() {
  const [a, p, r] = await Promise.all([
    fetch("/data/analysis.json").then(r => r.json()),
    fetch("/data/peaks.bin").then(r => r.ok ? r.arrayBuffer() : new ArrayBuffer(0)),
    fetch("/data/review.json").then(r => r.ok ? r.json() : {}).catch(() => ({})),
  ]);
  A = a; peaks = new Uint8Array(p);
  LANES = Object.keys(A.categories).map(cat => ({ cat, signal: LANE_SIGNAL[cat] || null }));
  if (A.meta.spec) {
    const sb = await fetch("/data/spec.bin").then(r => r.ok ? r.arrayBuffer() : null);
    if (sb) spec = buildSpecPyramid(new Uint8Array(sb), A.meta.spec);
  }
  let local = {};
  try { local = JSON.parse(localStorage.getItem("review:" + A.meta.sha256) || "{}"); } catch (e) { /* private mode */ }
  review = Object.keys(r).length ? r : local;
  dur = A.meta.duration;
  startMs = new Date(A.meta.start_clock).getTime();
  setView(0, dur);
  filt.cats = new Set(Object.keys(A.categories));
  A.flags.forEach(f => { f.label = A.categories[f.category]; });
  A.hitSegs = new Set(A.hits.map(h => h.seg));
  renderMeta(); renderTiles(); renderFilters(); renderLegend(); renderEvents(); renderTranscript();
  updateTime();
  resize();
}

// ------------------------------------------------------------------ header & tiles
function renderMeta() {
  const m = A.meta;
  const d = new Date(startMs);
  const meta = $("#meta");
  meta.textContent = "";
  meta.append(
    `${m.file} · ${d.toLocaleDateString(undefined, { weekday: "short", day: "numeric", month: "short", year: "numeric" })} · `
    + `${clock(0, false)}–${clock(dur, false)} (${fmtDur(dur)}) · start time from ${m.start_source} · `
    + (m.source_offset ? `window from ${offs(m.source_offset)} into the ${fmtDur(m.source_duration)} original · ` : ""));
  meta.append(el("code", null, "SHA-256 " + m.sha256.slice(0, 16) + "…"));
  meta.title = "SHA-256 " + m.sha256;
}

function renderTiles() {
  const s = A.signals, hop = A.meta.hop;
  const secsAbove = (arr, th) => arr.reduce((n, v) => n + (v >= th ? 1 : 0), 0) * hop;
  const byCat = c => A.flags.filter(f => f.category === c);
  const counts = { high: 0, med: 0, low: 0 };
  A.flags.forEach(f => counts[f.severity]++);
  const quiet = byCat("quiet").reduce((m, f) => Math.max(m, f.end - f.start), 0);
  const tiles = $("#tiles");
  tiles.textContent = "";
  const t = (v, l, sub) => {
    const d = el("div", "tile");
    d.append(el("div", "v", v), el("div", "l", l));
    if (sub instanceof Node) d.append(sub); else if (sub) d.append(el("div", "s", sub));
    tiles.append(d);
  };
  const sevs = el("div", "sevs");
  for (const k of ["high", "med", "low"]) sevs.append(el("span", "sev " + k, `${counts[k]} ${SEV_LABEL[k]}`));
  t(A.flags.length, "Red flags", sevs);
  t(byCat("hit").length, "Possible hits / bangs", `${byCat("hit").filter(f => f.severity === "high").length} followed by crying`);
  t(byCat("harsh").length, "Harsh-word moments", A.meta.transcribed ? `${A.hits.length} phrase matches` : "speech not transcribed");
  t(fmtDur(secsAbove(s.cry, 25)), "Crying (total)", `${byCat("cry").length} long episodes`);
  t(fmtDur(secsAbove(s.shout, 30)), "Shouting (total)", `${byCat("shout").length} flagged`);
  t(quiet ? fmtDur(quiet) : "—", "Longest quiet stretch", "no voices nearby");
}

function renderLegend() {
  const lg = $("#legend");
  lg.textContent = "";
  for (const k of ["high", "med", "low"]) lg.append(el("span", "sev " + k, SEV_LABEL[k] + " severity"));
  lg.append(el("span", "heat", "Shaded strip = detector confidence"));
  if (spec) lg.append(el("span", "spec-key", "Spectrum: brighter = more sound at that pitch (crying/screams show as bright bands at 1–4 kHz)"));
  lg.append(el("span", null, "Scroll to zoom · drag to pan · click to play"));
}

// ------------------------------------------------------------------ filters & events
function renderFilters() {
  const f = $("#filters");
  f.textContent = "";
  const chip = (label, on, fn) => {
    const b = el("button", "btn" + (on ? " on" : ""), label);
    b.setAttribute("aria-pressed", on);
    b.onclick = fn;
    f.append(b);
  };
  for (const [cat, label] of Object.entries(A.categories)) {
    const n = A.flags.filter(x => x.category === cat).length;
    chip(`${label} ${n}`, filt.cats.has(cat), () => { toggle(filt.cats, cat); renderFilters(); renderEvents(); draw(); });
  }
  f.append(el("span", "sep"));
  for (const k of ["high", "med", "low"]) {
    chip(SEV_LABEL[k], filt.sevs.has(k), () => { toggle(filt.sevs, k); renderFilters(); renderEvents(); draw(); });
  }
  f.append(el("span", "sep"));
  chip("Hide false alarms", filt.hideFalse, () => { filt.hideFalse = !filt.hideFalse; renderFilters(); renderEvents(); draw(); });
}
const toggle = (set, v) => set.has(v) ? set.delete(v) : set.add(v);

function visibleFlags() {
  let fl = A.flags.filter(f => filt.cats.has(f.category) && filt.sevs.has(f.severity)
    && !(filt.hideFalse && review[f.id]?.status === "false"));
  if (filt.sort === "sev") fl = fl.slice().sort((a, b) => SEV_RANK[b.severity] - SEV_RANK[a.severity] || a.start - b.start);
  return fl;
}

function renderEvents() {
  const list = $("#ev-list");
  const fl = visibleFlags();
  $("#ev-count").textContent = `${fl.length} of ${A.flags.length}`;
  list.textContent = "";
  if (!A.flags.length) { list.append(el("li", "empty", "No red flags found with the current settings.")); return; }
  if (!fl.length) { list.append(el("li", "empty", "No events match these filters.")); return; }
  for (const f of fl) list.append(eventRow(f));
}

function eventRow(f) {
  const r = review[f.id] || {};
  const li = el("li", "ev" + (f.id === selected ? " sel" : "") + (r.status === "false" ? " dismissed" : ""));
  li.dataset.id = f.id;
  const row = el("div", "ev-row");
  row.append(el("span", "ev-time", clock(f.start)), el("span", "sev " + f.severity, SEV_LABEL[f.severity]),
    el("span", "ev-cat", f.label), reasonEl("span", "ev-reason", f.reason));
  if (r.status) row.append(el("span", "ev-status " + r.status, STATUS[r.status]));
  li.append(row);
  if (f.text && f.id !== selected) { const t = el("div", "ev-text", f.text); t.dir = "rtl"; li.append(t); }
  li.onclick = e => { if (!e.target.closest(".ev-detail")) selectFlag(f.id, true); };
  if (f.id === selected) li.append(eventDetail(f, r));
  return li;
}

function eventDetail(f, r) {
  const d = el("div", "ev-detail");
  const span = `${clock(f.start)} – ${clock(f.end)} · ${fmtDur(f.end - f.start)} · at ${offs(f.start)} into the recording`;
  d.append(el("div", "evid", span + (f.count > 1 ? ` · ${f.count} detections merged` : "")));
  if (f.text) { const t = el("div", "he-full", f.text); t.dir = "rtl"; d.append(t); }
  d.append(el("div", "evid", evidenceText(f.evidence)));

  const act = el("div", "ev-actions");
  const play = el("button", "btn primary", "▶ Play from −5 s");
  play.onclick = () => playAt(f.start - 5);
  act.append(play);
  for (const [k, label] of Object.entries(STATUS)) {
    const b = el("button", `btn ${k}` + (r.status === k ? " on" : ""), label);
    b.onclick = () => setReview(f.id, { status: r.status === k ? undefined : k });
    act.append(b);
  }
  const clip = el("a", "btn", "⤓ Download clip");
  const c0 = Math.max(0, f.start - 15), c1 = Math.min(dur, f.end + 15);
  clip.href = `/clip?start=${c0.toFixed(1)}&end=${c1.toFixed(1)}&name=${encodeURIComponent(`${f.category}_${clock(f.start).replace(/:/g, "")}`)}`;
  clip.title = "WAV from 15 s before to 15 s after, cut from the original file";
  clip.style.textDecoration = "none";
  act.append(clip);
  d.append(act);

  const note = el("textarea");
  note.placeholder = "Notes (what you heard, who was speaking…)";
  note.value = r.note || "";
  note.oninput = () => setReview(f.id, { note: note.value }, false);
  d.append(note);
  return d;
}

function selectFlag(id, play) {
  selected = selected === id && !play ? null : id;
  const f = A.flags.find(x => x.id === id);
  if (f) {
    const span = view.t1 - view.t0;
    if (f.start < view.t0 || f.end > view.t1) {
      const w = Math.min(Math.max(span, (f.end - f.start) * 3), dur);
      setView(f.start - w * 0.3, f.start - w * 0.3 + w);
    }
    if (play) playAt(f.start - 5);
  }
  renderEvents();
  const li = $(`.ev[data-id="${CSS.escape(id)}"]`);
  if (li) li.scrollIntoView({ block: "nearest" });
  draw();
}

// ------------------------------------------------------------------ review persistence
let saveTimer;
function setReview(id, patch, rerender = true) {
  const r = { ...(review[id] || {}), ...patch, t: new Date().toISOString() };
  if (!r.status) delete r.status;
  if (!r.status && !r.note) delete review[id]; else review[id] = r;
  try { localStorage.setItem("review:" + A.meta.sha256, JSON.stringify(review)); } catch (e) { /* ignore */ }
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => fetch("/review", { method: "POST", body: JSON.stringify(review) }), 400);
  if (rerender) { renderEvents(); draw(); }
}

// ------------------------------------------------------------------ transcript
function renderTranscript() {
  const list = $("#tr-list");
  const q = $("#tr-search").value.trim();
  const onlyHits = $("#tr-hits").checked;
  list.textContent = "";
  if (!A.transcript.length) {
    list.append(el("li", "empty", A.meta.transcribed ? "No speech recognised." : "Speech was not transcribed (re-run analyze.py without --skip-transcribe)."));
    $("#tr-count").textContent = "";
    return;
  }
  const phrasesBySeg = {};
  A.hits.forEach(h => (phrasesBySeg[h.seg] ||= []).push(h));
  let n = 0;
  A.transcript.forEach((s, i) => {
    const hit = A.hitSegs.has(i);
    if (onlyHits && !hit) return;
    if (q && !s.text.includes(q)) return;
    n++;
    const li = el("li", "tr" + (hit ? " hit" : ""));
    li.dataset.i = i;
    li.append(el("span", "t", clock(s.start)));
    const x = el("span", "x" + (s.conf < 0.45 ? " lowconf" : ""));
    x.dir = "rtl";
    appendHighlighted(x, s.text, q, (phrasesBySeg[i] || []).map(h => h.heard));
    if (s.conf < 0.45) x.title = "Low recognition confidence";
    li.append(x);
    li.onclick = () => playAt(s.start - 1);
    list.append(li);
  });
  $("#tr-count").textContent = `${n} lines`;
}

function appendHighlighted(node, text, query, heard) {
  // mark the search query, else the matched harsh phrase words (normalised forms -> loose match on stems)
  const terms = [];
  if (query) terms.push(query);
  heard.forEach(h => h.split(" ").forEach(w => w.length > 1 && terms.push(w.replace(/[מנכפצ]$/, ""))));
  if (!terms.length) { node.textContent = text; return; }
  const esc = terms.map(t => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|");
  const re = new RegExp(`(${esc})`, "g");
  let last = 0;
  for (const m of text.matchAll(re)) {
    if (!m[0]) continue;
    node.append(text.slice(last, m.index));
    node.append(el("mark", null, m[0]));
    last = m.index + m[0].length;
  }
  node.append(text.slice(last));
}

let nowLine = -1;
function syncTranscript(t) {
  let idx = -1;
  for (let i = 0; i < A.transcript.length; i++) { if (A.transcript[i].start <= t + 0.2) idx = i; else break; }
  if (idx === nowLine) return;
  nowLine = idx;
  document.querySelectorAll(".tr.now").forEach(e => e.classList.remove("now"));
  const li = $(`.tr[data-i="${idx}"]`);
  if (li && A.transcript[idx].end + 3 > t) {
    li.classList.add("now");
    if (!audio.paused) li.scrollIntoView({ block: "nearest" });
  }
}

// ------------------------------------------------------------------ canvases
const ov = $("#overview"), dt = $("#detail");
const LABEL_W = 108, AXIS_H = 22, WAVE_H = 56, LANE_H = 34;
let SPEC_H = 0;  // set once the spectrogram is loaded

// ------------------------------------------------------------------ spectrogram
function buildSpecPyramid(data, m) {
  // level 0 = 0.1 s columns; each next level max-pools 10 columns, so whole-day views stay fast
  const bins = m.bins, levels = [{ hop: m.hop, data, n: data.length / bins }];
  while (levels[levels.length - 1].n > 4000) {
    const prev = levels[levels.length - 1], n = Math.ceil(prev.n / 10), out = new Uint8Array(n * bins);
    for (let c = 0; c < n; c++) {
      for (let k = c * 10; k < Math.min(prev.n, c * 10 + 10); k++) {
        for (let b = 0; b < bins; b++) {
          const v = prev.data[k * bins + b];
          if (v > out[c * bins + b]) out[c * bins + b] = v;
        }
      }
    }
    levels.push({ hop: prev.hop * 10, data: out, n });
  }
  SPEC_H = 112;
  return { levels, bins, fmin: m.fmin, fmax: m.fmax };
}

// single-hue sequential ramp: background -> accent -> bright (dark mode) / dark (light mode)
let specLut = null, specLutKey = "";
function lut() {
  const key = css("--surface") + css("--accent");
  if (specLut && specLutKey === key) return specLut;
  const hex = h => { h = h.replace("#", ""); return [0, 2, 4].map(i => parseInt(h.slice(i, i + 2), 16)); };
  const bg = hex(css("--surface")), mid = hex(css("--accent"));
  const dark = (bg[0] + bg[1] + bg[2]) / 3 < 128;
  const end = dark ? [236, 243, 255] : [10, 30, 80];
  specLut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = Math.pow(i / 255, 1.7), [a, b, u] = t < 0.6 ? [bg, mid, t / 0.6] : [mid, end, (t - 0.6) / 0.4];
    for (let c = 0; c < 3; c++) specLut[i * 3 + c] = a[c] + (b[c] - a[c]) * u;
  }
  specLutKey = key;
  return specLut;
}

const specCanvas = document.createElement("canvas");
function drawSpectrogram(g, x0, y, W, T) {
  const { levels, bins } = spec;
  const secPerPx = (T(x0 + W) - T(x0)) / W;
  let lv = levels[0];
  for (const l of levels) if (l.hop <= secPerPx) lv = l;
  const cols = Math.max(1, Math.round(W));
  specCanvas.width = cols; specCanvas.height = bins;
  const sg = specCanvas.getContext("2d"), img = sg.createImageData(cols, bins), L = lut();
  const px = img.data;
  for (let c = 0; c < cols; c++) {
    let a = Math.floor(T(x0 + c) / lv.hop), b = Math.max(a + 1, Math.floor(T(x0 + c + 1) / lv.hop));
    a = Math.max(0, a); b = Math.min(b, lv.n);
    for (let bin = 0; bin < bins; bin++) {
      let m = 0;
      for (let k = a; k < b; k++) { const v = lv.data[k * bins + bin]; if (v > m) m = v; }
      const o = ((bins - 1 - bin) * cols + c) * 4;   // low frequencies at the bottom
      px[o] = L[m * 3]; px[o + 1] = L[m * 3 + 1]; px[o + 2] = L[m * 3 + 2]; px[o + 3] = 255;
    }
  }
  sg.putImageData(img, 0, 0);
  g.imageSmoothingEnabled = true;
  g.drawImage(specCanvas, x0, y, W, SPEC_H);
  // frequency labels (Slaney mel scale, as librosa)
  const mel = f => f < 1000 ? f / (200 / 3) : 15 + Math.log(f / 1000) / (Math.log(6.4) / 27);
  const m0 = mel(spec.fmin), m1 = mel(spec.fmax);
  g.font = "11px system-ui"; g.textAlign = "right"; g.fillStyle = css("--ink-3");
  for (const [f, label] of [[500, "500 Hz"], [2000, "2 kHz"], [6000, "6 kHz"]]) {
    const yy = y + SPEC_H - (mel(f) - m0) / (m1 - m0) * SPEC_H;
    g.fillText(label, x0 - 6, yy);
    g.fillRect(x0 - 4, Math.round(yy), 3, 1);
  }
  g.textAlign = "left";
  g.fillText("Spectrum", 0, y + 10);
  drawSpectrogram.freqAt = yy => {
    const mm = m0 + (y + SPEC_H - yy) / SPEC_H * (m1 - m0);
    return mm < 15 ? mm * (200 / 3) : 1000 * Math.exp((mm - 15) * Math.log(6.4) / 27);
  };
  drawSpectrogram.y = y;
}
let hitRects = [];

function setupCanvas(c) {
  const r = c.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  c.width = Math.round(r.width * dpr); c.height = Math.round(r.height * dpr);
  const g = c.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { g, w: r.width, h: r.height };
}

function resize() {
  dt.style.height = `${AXIS_H + WAVE_H + (SPEC_H ? SPEC_H + 8 : 0) + LANE_H * LANES.length + 6}px`;
  draw();
}

function setView(t0, t1) {
  let w = Math.min(Math.max(t1 - t0, 10), dur);
  t0 = Math.max(0, Math.min(t0, dur - w));
  view = { t0, t1: t0 + w };
  $("#tl-range").textContent = `Showing ${clock(view.t0)} – ${clock(view.t1)} (${fmtDur(w)})`;
}

function niceStep(span, px) {
  const target = span / Math.max(2, px / 90);
  const steps = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200];
  return steps.find(s => s >= target) || 7200;
}

let drawQueued = false;
function draw() {
  if (!A || drawQueued) return;
  drawQueued = true;
  requestAnimationFrame(() => { drawQueued = false; drawOverview(); drawDetail(); });
}

function drawOverview() {
  const { g, w, h } = setupCanvas(ov);
  const x0 = LABEL_W, W = w - LABEL_W;
  const X = t => x0 + (t / dur) * W;
  g.clearRect(0, 0, w, h);
  g.fillStyle = css("--ink-3"); g.font = "11px system-ui"; g.textBaseline = "middle";
  g.fillText("Whole day", 0, h / 2);
  // loudness envelope (per-pixel max)
  const db = A.signals.loud_db, n = db.length;
  g.fillStyle = css("--wave");
  for (let px = 0; px < W; px++) {
    const a = Math.floor(px / W * n), b = Math.max(a + 1, Math.floor((px + 1) / W * n));
    let m = -90;
    for (let i = a; i < b; i++) if (db[i] > m) m = db[i];
    const v = Math.max(0, Math.min(1, (m + 70) / 60));
    const bh = v * (h - 14);
    g.fillRect(x0 + px, h - 2 - bh, 1, bh);
  }
  // flag ticks on top row
  for (const f of visibleFlags().slice().sort((a, b) => SEV_RANK[a.severity] - SEV_RANK[b.severity])) {
    g.fillStyle = css("--sev-" + f.severity);
    const xa = X(f.start), xb = Math.max(X(f.end), xa + 3);
    g.fillRect(xa, 1, xb - xa, 8);
  }
  // viewport
  if (view.t1 - view.t0 < dur - 1) {
    g.fillStyle = "rgba(127,127,127,.15)";
    g.fillRect(X(view.t0), 0, Math.max(2, X(view.t1) - X(view.t0)), h);
    g.strokeStyle = css("--accent"); g.lineWidth = 1.5;
    g.strokeRect(X(view.t0) + .75, .75, Math.max(2, X(view.t1) - X(view.t0)) - 1.5, h - 1.5);
  }
  // playhead
  g.fillStyle = css("--accent");
  g.fillRect(X(audio.currentTime) - 1, 0, 2, h);
  // drag selection
  if (ovDrag && Math.abs(ovDrag.x1 - ovDrag.x0) > 4) {
    g.fillStyle = "rgba(47,111,222,.2)";
    g.fillRect(Math.min(ovDrag.x0, ovDrag.x1), 0, Math.abs(ovDrag.x1 - ovDrag.x0), h);
  }
}

function drawDetail() {
  const { g, w, h } = setupCanvas(dt);
  const x0 = LABEL_W, W = w - LABEL_W, span = view.t1 - view.t0;
  const X = t => x0 + ((t - view.t0) / span) * W;
  const T = x => view.t0 + ((x - x0) / W) * span;
  g.clearRect(0, 0, w, h);
  hitRects = [];
  const ink2 = css("--ink-2"), ink3 = css("--ink-3"), grid = css("--grid"), heat = css("--heat");

  // grid + axis
  const step = niceStep(span, W);
  g.font = "11px system-ui"; g.textBaseline = "middle"; g.textAlign = "center";
  const firstTick = Math.ceil((startMs / 1000 + view.t0) / step) * step - startMs / 1000;
  for (let t = firstTick; t <= view.t1; t += step) {
    const x = X(t);
    g.fillStyle = grid; g.fillRect(Math.round(x), AXIS_H, 1, h - AXIS_H);
    if (x > x0 + 16 && x < w - 24) { g.fillStyle = ink3; g.fillText(clock(t, step < 60), x, AXIS_H / 2); }
  }
  g.textAlign = "left";

  // waveform
  const wy = AXIS_H, mid = wy + WAVE_H / 2;
  g.fillStyle = ink3; g.fillText("Sound level", 0, mid);
  g.fillStyle = css("--wave");
  const ph = A.meta.peaks_hop, pn = peaks.length;
  if (pn) {
    for (let px = 0; px < W; px++) {
      const a = Math.floor(T(x0 + px) / ph), b = Math.max(a + 1, Math.floor(T(x0 + px + 1) / ph));
      if (a >= pn || b <= 0) continue;
      let m = 0;
      for (let i = Math.max(0, a); i < Math.min(b, pn); i++) if (peaks[i] > m) m = peaks[i];
      const v = Math.max(0, (m / 3 - 80 + 70) / 70);   // -70..0 dBFS -> 0..1
      const bh = Math.max(1, v * (WAVE_H - 6));
      g.fillRect(x0 + px, mid - bh / 2, 1, bh);
    }
  }

  // spectrogram
  const lanesY = AXIS_H + WAVE_H + (spec ? SPEC_H + 8 : 0);
  if (spec) drawSpectrogram(g, x0, AXIS_H + WAVE_H + 4, W, T);

  // lanes
  const flags = visibleFlags();
  const hop = A.meta.hop;
  LANES.forEach((lane, li) => {
    const y = lanesY + li * LANE_H;
    g.fillStyle = grid; g.fillRect(0, y, w, 1);
    g.fillStyle = filt.cats.has(lane.cat) ? ink2 : ink3;
    g.font = "12px system-ui";
    g.fillText(A.categories[lane.cat], 0, y + LANE_H / 2);
    // detector confidence strip
    const sig = lane.signal && A.signals[lane.signal];
    if (sig) {
      for (let px = 0; px < W; px += 2) {
        const a = Math.floor(T(x0 + px) / hop), b = Math.max(a + 1, Math.floor(T(x0 + px + 2) / hop));
        let m = 0;
        for (let i = Math.max(0, a); i < Math.min(b, sig.length); i++) if (sig[i] > m) m = sig[i];
        if (m < 8) continue;
        g.fillStyle = `rgba(${heat}, ${Math.min(0.45, m / 100 * 0.6)})`;
        g.fillRect(x0 + px, y + LANE_H - 9, 2, 6);
      }
    }
    // flag blocks
    for (const f of flags) {
      if (f.category !== lane.cat || f.end < view.t0 || f.start > view.t1) continue;
      let xa = X(f.start), xb = X(f.end);
      if (xb - xa < 6) { const c = (xa + xb) / 2; xa = c - 3; xb = c + 3; }
      const bx = Math.max(x0, xa), bw = Math.min(x0 + W, xb) - bx;
      if (bw <= 0) continue;
      const by = y + 5, bh = LANE_H - 16;
      const st = review[f.id]?.status;
      g.globalAlpha = st === "false" ? 0.3 : 1;
      g.fillStyle = css("--sev-" + f.severity);
      roundRect(g, bx, by, bw, bh, 3); g.fill();
      g.globalAlpha = 1;
      if (f.id === selected) { g.strokeStyle = css("--ink"); g.lineWidth = 2; roundRect(g, bx - 2, by - 2, bw + 4, bh + 4, 4); g.stroke(); }
      if (st === "confirmed") { g.fillStyle = css("--ink"); g.fillRect(bx, by + bh + 1, bw, 2); }
      hitRects.push({ f, x: bx - 4, y: by - 4, w: bw + 8, h: bh + 8 });
    }
  });

  // playhead
  const pt = audio.currentTime;
  if (pt >= view.t0 && pt <= view.t1) {
    g.fillStyle = css("--accent");
    g.fillRect(X(pt) - 1, AXIS_H, 2, h - AXIS_H);
  }
  // hover crosshair
  if (hoverX != null && hoverX > x0) {
    g.fillStyle = ink3; g.fillRect(Math.round(hoverX), AXIS_H, 1, h - AXIS_H);
  }
  drawDetail.T = T; drawDetail.x0 = x0;
}

function roundRect(g, x, y, w, h, r) {
  r = Math.min(r, w / 2, h / 2);
  g.beginPath(); g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r);
  g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath();
}

// ------------------------------------------------------------------ canvas interaction
let hoverX = null, drag = null, ovDrag = null;
const tip = $("#tip");

function flagAt(x, y) {
  let best = null;
  for (const r of hitRects) if (x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h) {
    if (!best || SEV_RANK[r.f.severity] > SEV_RANK[best.severity]) best = r.f;
  }
  return best;
}

function showTip(e, f, t) {
  tip.textContent = "";
  if (f) {
    tip.append(el("b", null, `${clock(f.start)} · ${f.label}`), document.createElement("br"));
    tip.append(el("span", "sev " + f.severity, SEV_LABEL[f.severity]), " ", reasonEl("span", null, f.reason));
    if (f.text) { const he = el("div", "he", f.text.length > 160 ? f.text.slice(0, 160) + "…" : f.text); he.dir = "rtl"; tip.append(he); }
  } else {
    tip.append(el("b", null, clock(t)), el("span", "muted", `  ${offs(t)} in`));
    if (spec && e.offsetY >= drawSpectrogram.y && e.offsetY <= drawSpectrogram.y + SPEC_H) {
      const hz = drawSpectrogram.freqAt(e.offsetY);
      tip.append(document.createElement("br"), el("span", "muted", `≈ ${hz >= 1000 ? (hz / 1000).toFixed(1) + " kHz" : Math.round(hz) + " Hz"}`));
    }
  }
  tip.hidden = false;
  const card = tip.parentElement.getBoundingClientRect();
  let x = e.clientX - card.left + 14, y = e.clientY - card.top + 14;
  if (x + 340 > card.width) x = Math.max(0, e.clientX - card.left - 350);
  tip.style.left = x + "px"; tip.style.top = y + "px";
}

dt.addEventListener("pointerdown", e => {
  const r = dt.getBoundingClientRect();
  drag = { x: e.clientX, t0: view.t0, t1: view.t1, moved: false, lx: e.clientX - r.left, ly: e.clientY - r.top };
  dt.setPointerCapture(e.pointerId);
});
dt.addEventListener("pointermove", e => {
  const r = dt.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
  if (drag) {
    const dx = e.clientX - drag.x;
    if (Math.abs(dx) > 3) drag.moved = true;
    if (drag.moved) {
      dt.classList.add("dragging");
      const sec = dx / (r.width - LABEL_W) * (drag.t1 - drag.t0);
      setView(drag.t0 - sec, drag.t1 - sec);
      tip.hidden = true;
      draw();
      return;
    }
  }
  hoverX = x;
  if (x < LABEL_W) { tip.hidden = true; draw(); return; }
  const f = flagAt(x, y);
  showTip(e, f, drawDetail.T(x));
  dt.style.cursor = f ? "pointer" : "";
  draw();
});
dt.addEventListener("pointerup", e => {
  if (drag && !drag.moved && drag.lx > LABEL_W) {
    const f = flagAt(drag.lx, drag.ly);
    if (f) selectFlag(f.id, true); else playAt(drawDetail.T(drag.lx));
  }
  drag = null; dt.classList.remove("dragging");
});
dt.addEventListener("pointerleave", () => { hoverX = null; tip.hidden = true; draw(); });
dt.addEventListener("wheel", e => {
  e.preventDefault();
  const r = dt.getBoundingClientRect(), x = e.clientX - r.left;
  const span = view.t1 - view.t0;
  if (Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
    const sec = e.deltaX / (r.width - LABEL_W) * span;
    setView(view.t0 + sec, view.t1 + sec);
  } else {
    const at = x > LABEL_W ? drawDetail.T(x) : (view.t0 + view.t1) / 2;
    const k = Math.exp(e.deltaY * 0.0025);
    const ns = Math.min(dur, Math.max(10, span * k));
    const frac = (at - view.t0) / span;
    setView(at - frac * ns, at - frac * ns + ns);
  }
  draw();
}, { passive: false });

ov.addEventListener("pointerdown", e => {
  const r = ov.getBoundingClientRect();
  ovDrag = { x0: e.clientX - r.left, x1: e.clientX - r.left };
  ov.setPointerCapture(e.pointerId);
});
ov.addEventListener("pointermove", e => {
  if (!ovDrag) return;
  ovDrag.x1 = e.clientX - ov.getBoundingClientRect().left;
  draw();
});
ov.addEventListener("pointerup", e => {
  if (!ovDrag) return;
  const r = ov.getBoundingClientRect(), W = r.width - LABEL_W;
  const T = x => Math.max(0, Math.min(dur, (x - LABEL_W) / W * dur));
  if (Math.abs(ovDrag.x1 - ovDrag.x0) > 4) {
    const a = T(Math.min(ovDrag.x0, ovDrag.x1)), b = T(Math.max(ovDrag.x0, ovDrag.x1));
    setView(a, b);
  } else {
    const c = T(ovDrag.x0), span = view.t1 - view.t0;
    if (span >= dur - 1) setView(c - 300, c + 300); else setView(c - span / 2, c + span / 2);
  }
  ovDrag = null;
  draw();
});

document.querySelectorAll("[data-zoom]").forEach(b => b.onclick = () => {
  const z = b.dataset.zoom, span = view.t1 - view.t0;
  const c = audio.currentTime >= view.t0 && audio.currentTime <= view.t1 ? audio.currentTime : (view.t0 + view.t1) / 2;
  const ns = z === "all" ? dur : z === "in" ? span / 2 : z === "out" ? span * 2 : +z;
  if (z === "all") setView(0, dur); else setView(c - ns / 2, c + ns / 2);
  draw();
});

// ------------------------------------------------------------------ player
let ctx, gain;
function playAt(t) {
  audio.currentTime = Math.max(0, Math.min(dur, t));
  audio.play();
  if (audio.currentTime < view.t0 || audio.currentTime > view.t1) {
    const span = view.t1 - view.t0;
    setView(audio.currentTime - span * 0.2, audio.currentTime + span * 0.8);
  }
  draw();
}
$("#play").onclick = () => audio.paused ? audio.play() : audio.pause();
audio.addEventListener("play", () => { $("#play").textContent = "❚❚ Pause"; tick(); });
audio.addEventListener("pause", () => { $("#play").textContent = "▶ Play"; draw(); });
document.querySelectorAll("[data-skip]").forEach(b => b.onclick = () => skip(+b.dataset.skip));
function skip(s) { audio.currentTime = Math.max(0, Math.min(dur, audio.currentTime + s)); updateTime(); draw(); }
$("#speed").onchange = e => { audio.playbackRate = +e.target.value; };
$("#boost").oninput = e => {
  const v = +e.target.value;
  $("#boost-v").textContent = v + "×";
  if (!ctx && v > 1) {
    ctx = new AudioContext();
    const src = ctx.createMediaElementSource(audio);
    gain = ctx.createGain();
    const comp = ctx.createDynamicsCompressor();
    comp.threshold.value = -6; comp.ratio.value = 12;
    src.connect(gain).connect(comp).connect(ctx.destination);
  }
  if (gain) gain.gain.value = v;
};
$("#prev-flag").onclick = () => jumpFlag(-1);
$("#next-flag").onclick = () => jumpFlag(1);

function jumpFlag(dir) {
  const fl = visibleFlags().slice().sort((a, b) => a.start - b.start);
  const cur = selected ? A.flags.find(f => f.id === selected)?.start ?? audio.currentTime : audio.currentTime;
  const f = dir > 0 ? fl.find(f => f.start > cur + 0.5) : fl.slice().reverse().find(f => f.start < cur - 0.5);
  if (f) selectFlag(f.id, true);
}

function updateTime() {
  const t = audio.currentTime;
  $("#clock").textContent = clock(t);
  $("#offset").textContent = `${offs(t)} / ${offs(dur)} into recording`;
  syncTranscript(t);
}
function tick() {
  updateTime();
  if ($("#follow").checked && !drag) {
    const t = audio.currentTime, span = view.t1 - view.t0;
    if (t > view.t1 - span * 0.02 || t < view.t0) setView(t - span * 0.1, t + span * 0.9);
  }
  draw();
  if (!audio.paused) requestAnimationFrame(tick);
}
audio.addEventListener("seeked", updateTime);

// ------------------------------------------------------------------ keyboard
document.addEventListener("keydown", e => {
  if (e.target.matches("input[type=search], textarea, select")) {
    if (e.key === "Escape") e.target.blur();
    return;
  }
  const k = e.key;
  if (k === " ") { e.preventDefault(); $("#play").click(); }
  else if (k === "ArrowLeft") { e.preventDefault(); skip(e.shiftKey ? -30 : -5); }
  else if (k === "ArrowRight") { e.preventDefault(); skip(e.shiftKey ? 30 : 5); }
  else if (k === "j" || k === "J") jumpFlag(-1);
  else if (k === "k" || k === "K") jumpFlag(1);
  else if (k === "/") { e.preventDefault(); $("#tr-search").focus(); }
  else if (selected && ["1", "2", "3"].includes(k)) {
    const st = { 1: "confirmed", 2: "unsure", 3: "false" }[k];
    setReview(selected, { status: review[selected]?.status === st ? undefined : st });
  }
});

// ------------------------------------------------------------------ export
function download(name, text, type) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

$("#btn-csv").onclick = () => {
  const q = v => `"${String(v ?? "").replace(/"/g, '""')}"`;
  const rows = [["clock_start", "clock_end", "offset_start_s", "offset_end_s", "category", "severity", "reason", "review", "note", "transcript"]];
  for (const f of A.flags) {
    const r = review[f.id] || {};
    rows.push([clock(f.start), clock(f.end), f.start, f.end, f.label, SEV_LABEL[f.severity], f.reason, STATUS[r.status] || "", r.note || "", f.text]);
  }
  download(`${A.meta.file}-flags.csv`, "﻿" + rows.map(r => r.map(q).join(",")).join("\n"), "text/csv");
};

$("#btn-report").onclick = () => {
  const confirmed = A.flags.filter(f => review[f.id]?.status === "confirmed");
  const list = confirmed.length ? confirmed : A.flags.filter(f => review[f.id]?.status !== "false" && f.severity !== "low");
  const d = document.implementation.createHTMLDocument(`Recording review - ${A.meta.file}`);
  const cs = d.createElement("meta"); cs.setAttribute("charset", "utf-8"); d.head.prepend(cs);
  const st = d.createElement("style");
  st.textContent = `body{font:13px/1.45 system-ui,sans-serif;margin:28px;color:#111}h1{font-size:20px;margin:0 0 4px}
    table{border-collapse:collapse;width:100%;margin-top:14px}td,th{border:1px solid #ccc;padding:6px 8px;vertical-align:top;text-align:left}
    th{background:#f2f2f2}.he{direction:rtl;text-align:right}.m{color:#555}.b{margin-top:10px}@media print{button{display:none}}`;
  d.head.append(st);
  const add = (tag, text, cls, parent = d.body) => { const e = d.createElement(tag); if (text != null) e.textContent = text; if (cls) e.className = cls; parent.append(e); return e; };
  add("h1", "Recording review: flagged events");
  add("div", `File: ${A.meta.file} · Recorded ${new Date(startMs).toLocaleString()} – ${clock(dur)} (${fmtDur(dur)})`, "m");
  add("div", `SHA-256 of the original file: ${A.meta.sha256}`, "m");
  add("div", `Report generated ${new Date().toLocaleString()}. ${confirmed.length ? "Events marked “Confirmed” by the reviewer." : "No events confirmed yet; listing all medium/high automatic flags not dismissed."}`, "m");
  add("div", "Flags were produced automatically (sound-event detection and Hebrew speech recognition) and reviewed by listening. Times are taken from the recording.", "m b");
  const tb = add("table");
  const hr = add("tr", null, null, tb);
  ["Time", "Offset", "Type", "Severity", "What was detected", "Transcript", "Reviewer note"].forEach(h => add("th", h, null, hr));
  for (const f of list) {
    const tr = add("tr", null, null, tb), r = review[f.id] || {};
    add("td", `${clock(f.start)}–${clock(f.end)}`, null, tr);
    add("td", offs(f.start), null, tr);
    add("td", f.label, null, tr);
    add("td", SEV_LABEL[f.severity], null, tr);
    tr.append(reasonEl("td", null, f.reason, d));
    add("td", f.text, "he", tr);
    add("td", r.note || "", null, tr);
  }
  const b = add("button", "Print / Save as PDF", "b");
  b.setAttribute("onclick", "print()");
  const html = "<!doctype html>\n" + d.documentElement.outerHTML;
  const url = URL.createObjectURL(new Blob([html], { type: "text/html" }));
  const w = window.open(url, "_blank");
  if (!w) download(`${A.meta.file}-report.html`, html, "text/html");  // pop-up blocked
  setTimeout(() => URL.revokeObjectURL(url), 60000);
};

// ------------------------------------------------------------------ misc wiring
$("#sort").onchange = e => { filt.sort = e.target.value; renderEvents(); };
$("#tr-search").oninput = renderTranscript;
$("#tr-hits").onchange = renderTranscript;
$("#btn-theme").onclick = () => {
  const root = document.documentElement;
  const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = dark ? "light" : "dark";
  try { localStorage.setItem("theme", root.dataset.theme); } catch (e) { /* ignore */ }
  draw();
};
try { const th = localStorage.getItem("theme"); if (th) document.documentElement.dataset.theme = th; } catch (e) { /* ignore */ }
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
window.addEventListener("resize", draw);

load().catch(err => { $("#meta").textContent = "Could not load analysis: " + err; });
