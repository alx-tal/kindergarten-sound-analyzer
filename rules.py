"""Turn raw signals (loudness, sound-event scores, transcript) into red flags.

All signals share one time grid of HOP seconds. Pure numpy, so it is fast to
re-run after editing config.yaml or keywords_he.txt.
"""
import re
import unicodedata

import numpy as np

HOP = 0.5
SEV_RANK = {"low": 0, "med": 1, "high": 2}

CATEGORIES = {
    "hit":    "Possible hit",
    "shout":  "Shouting",
    "harsh":  "Harsh words",
    "cry":    "Crying",
    "scream": "Screaming",
    "quiet":  "Quiet / alone",
    "device": "Device noticed?",
    "conceal": "Hiding from parents?",
    "listen": "Worth a listen",
}
KEYWORD_PREFIX = {
    "harsh": "Said",
    "device": "May have noticed the recorder",
    "conceal": "Possible concealment",
}


# ---------------------------------------------------------------- helpers

def smooth(x, seconds):
    n = max(1, int(round(seconds / HOP)))
    if n == 1:
        return x
    k = np.ones(n) / n
    return np.convolve(x, k, mode="same")


def runs(x, on, off, min_s=0.0, gap_s=0.0):
    """Hysteresis segmentation -> list of (start_idx, end_idx) half-open."""
    segs, active, start = [], False, 0
    for i, v in enumerate(x):
        if not active and v >= on:
            active, start = True, i
        elif active and v < off:
            segs.append([start, i])
            active = False
    if active:
        segs.append([start, len(x)])
    merged = []
    gap = int(round(gap_s / HOP))
    for s in segs:
        if merged and s[0] - merged[-1][1] <= gap:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    min_n = int(round(min_s / HOP))
    return [(a, b) for a, b in merged if b - a >= max(1, min_n)]


def t(i):
    return round(i * HOP, 2)


def fmt_dur(s):
    s = int(round(s))
    if s < 60:
        return f"{s}s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m}m {s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m"


# ---------------------------------------------------------------- Hebrew text

_FINALS = str.maketrans("ךםןףץ", "כמנפצ")
_PREFIXES = "ושהבכלמ"


def norm_he(text):
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.translate(_FINALS)
    text = re.sub(r"[^\w\s]", " ", text)
    # spelling with/without matres lectionis: "ארוויץ" ~ "ארויץ"
    text = text.replace("וו", "ו").replace("יי", "י")
    return text.split()


def edit1(a, b):
    """True if a and b differ by at most one substitution/insertion/deletion."""
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) <= 1
    if len(a) > len(b):
        a, b = b, a
    for i in range(len(b)):
        if a == b[:i] + b[i + 1:]:
            return True
    return False


def token_match(tok, kw):
    """Returns 'exact', 'fuzzy' or None."""
    cands = [tok] + [tok[p:] for p in range(1, 3) if len(tok) > p and all(c in _PREFIXES for c in tok[:p])]
    if kw in cands:
        return "exact"
    # speech recognition often misspells by one letter (ב/ו, ט/ת, ק/כ …); only on whole words of 5+
    # letters — shorter or prefix-stripped words collide with everyday words ("בשביל"→"דביל")
    if len(kw) >= 5 and edit1(tok, kw):
        return "fuzzy"
    return None


def load_keywords(path):
    kws = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            phrase, sev, cat = (line.split("|") + ["", ""])[:3]
            sev = sev.strip() or "med"
            cat = cat.strip() or "harsh"
            toks = norm_he(phrase)
            if toks:
                kws.append({"phrase": phrase.strip(), "tokens": toks, "severity": sev, "category": cat})
    return kws


def find_keyword_hits(transcript, keywords):
    """Returns list of hits with precise times (word timestamps when available)."""
    hits = []
    for si, seg in enumerate(transcript):
        words = seg.get("words") or []
        if words:
            toks = [(norm_he(w["w"]), w["s"], w["e"]) for w in words]
            flat = [(tk, s, e) for tks, s, e in toks for tk in tks]
        else:
            flat = [(tk, seg["start"], seg["end"]) for tk in norm_he(seg["text"])]
        for kw in keywords:
            n = len(kw["tokens"])
            for i in range(len(flat) - n + 1):
                m = [token_match(flat[i + j][0], kw["tokens"][j]) for j in range(n)]
                if all(m):
                    fuzzy = "fuzzy" in m
                    if fuzzy and kw["category"] != "harsh":
                        continue  # "מחליט" (decides) is one letter from "מקליט" (records)
                    sev = kw["severity"]
                    if fuzzy:  # approximate matches are one step less certain
                        sev = {"high": "med", "med": "low", "low": "low"}[sev]
                    hits.append({
                        "seg": si, "phrase": kw["phrase"], "severity": sev, "fuzzy": fuzzy,
                        "category": kw["category"],
                        "heard": " ".join(flat[i + j][0] for j in range(n)),
                        "start": round(flat[i][1], 2), "end": round(flat[i + n - 1][2], 2),
                    })
    # keep the most severe/longest phrase when phrases overlap ("סתום" inside "סתום את הפה")
    hits.sort(key=lambda h: (h["start"], -SEV_RANK[h["severity"]], -(h["end"] - h["start"])))
    out = []
    for h in hits:
        if out and h["start"] < out[-1]["end"] and h["seg"] == out[-1]["seg"]:
            continue
        out.append(h)
    return out


def text_between(transcript, start, end, pad=2.0):
    parts = [s["text"].strip() for s in transcript if s["end"] >= start - pad and s["start"] <= end + pad]
    return " ".join(parts)


# ---------------------------------------------------------------- rules

def build_flags(sig, loud_db, transcript, keywords, cfg):
    r = cfg["rules"]
    n = len(loud_db)
    flags = []

    def add(cat, sev, a, b, reason, **ev):
        flags.append({
            "category": cat, "severity": sev,
            "start": t(a), "end": t(max(b, a + 1)),
            "reason": reason, "evidence": ev,
        })

    cry = smooth(sig["cry"], 2.0)
    shout = smooth(sig["shout"], 1.0)
    scream = smooth(sig["scream"], 1.0)
    adult = smooth(np.maximum(sig["adult"], sig["speech"]), 2.0)
    impact = sig["impact_max"]

    # local loudness baseline (30 s median) for spike detection
    win = int(30 / HOP)
    pad = np.pad(loud_db, (win // 2, win // 2), mode="edge")
    step = max(1, win // 10)
    coarse = np.array([np.median(pad[i:i + win]) for i in range(0, n, step)])
    baseline = np.repeat(coarse, step)[:n]
    spike = loud_db - baseline

    # speech coverage from the transcript (in case the classifier misses adults)
    said = np.zeros(n, bool)
    for s in transcript:
        said[int(s["start"] / HOP):int(np.ceil(s["end"] / HOP))] = True

    # --- crying
    cry_segs = runs(cry, r["cry_on"], r["cry_off"], r["cry_min_s"], gap_s=6)
    for a, b in cry_segs:
        dur = (b - a) * HOP
        adult_frac = float(np.mean((adult[a:b] > 0.3) | said[a:b]))
        peak = float(cry[a:b].max())
        if dur >= r["unanswered_min_s"] and adult_frac <= r["unanswered_adult_frac"]:
            sev = "high" if dur >= r["cry_very_long_s"] else "med"
            add("cry", sev, a, b,
                f"Crying for {fmt_dur(dur)} with almost no adult voice nearby ({adult_frac:.0%} of the time)",
                duration_s=round(dur, 1), adult_voice_frac=round(adult_frac, 2), peak=round(peak, 2),
                rule="unanswered_crying")
        elif dur >= r["cry_very_long_s"]:
            add("cry", "high", a, b, f"Prolonged crying: {fmt_dur(dur)}",
                duration_s=round(dur, 1), adult_voice_frac=round(adult_frac, 2), peak=round(peak, 2),
                rule="prolonged_crying")
        elif dur >= r["cry_long_s"]:
            add("cry", "med", a, b, f"Crying for {fmt_dur(dur)}",
                duration_s=round(dur, 1), adult_voice_frac=round(adult_frac, 2), peak=round(peak, 2),
                rule="prolonged_crying")

    # --- impact sounds (optionally followed by crying)
    cry_on_mask = cry >= r["cry_on"]
    w = int(r["impact_cry_window_s"] / HOP)
    # a transient: loud jump that is over within ~1 s (a slap, a bang — not a shout)
    hot = (spike >= r["impact_spike_db"]).astype(int)
    hot_len = np.convolve(hot, np.ones(5, int), mode="same")
    transient = (spike >= r["sudden_spike_db"]) & (hot_len <= 2)
    classified = (impact >= r["impact_on"]) & (spike >= r["impact_spike_db"])
    imp_idx = np.where(classified | transient)[0]
    last = -10**9
    for i in imp_idx:
        if i - last < int(3 / HOP):
            continue
        kind = "impact sound" if classified[i] else "sudden loud sound"
        ev = dict(impact_score=round(float(impact[i]), 2), spike_db=round(float(spike[i]), 1),
                  classifier=bool(classified[i]))
        before = cry_on_mask[max(0, i - int(3 / HOP)):i].mean() if i > 0 else 0
        after = cry_on_mask[i:i + w + 1]
        if after.any() and before < 0.3:
            last = i
            add("hit", "high", i - 2, i + w, f"Sharp {kind}, then crying started within seconds",
                rule="impact_then_cry", **ev)
        elif after.any():
            last = i
            add("hit", "med", i - 2, i + w, f"Sharp {kind} while the child was crying",
                rule="impact_during_cry", **ev)
        elif r.get("impact_alone") and (
                (classified[i] and impact[i] >= r["impact_alone_on"] and spike[i] >= r["impact_alone_spike_db"])
                or (transient[i] and spike[i] >= r["impact_alone_spike_db"])):
            last = i
            add("hit", "low", i - 1, i + 2, f"Strong {kind} (no crying after)", rule="impact_alone", **ev)

    # --- harsh words
    hits = find_keyword_hits(transcript, keywords)
    for h in hits:
        a, b = int(h["start"] / HOP), int(np.ceil(h["end"] / HOP))
        loud = float(spike[a:b + 1].max()) if b >= a else 0.0
        sev = h["severity"]
        if loud >= 12:
            sev = {"low": "med", "med": "high", "high": "high"}[sev]
        cat = h["category"]
        reason = f"{KEYWORD_PREFIX[cat]}: “{h['phrase']}”" + (" (loudly)" if loud >= 12 else "")
        if h["fuzzy"]:
            reason += f" — approximate, heard “{h['heard']}”"
        add(cat, sev, a, b, reason,
            phrase=h["phrase"], heard=h["heard"], fuzzy=h["fuzzy"], spike_db=round(loud, 1), rule="keyword")

    # --- shouting
    hit_times = np.array([h["start"] for h in hits if h["category"] == "harsh"])
    for a, b in runs(shout, r["shout_on"], r["shout_off"], r["shout_min_s"], gap_s=3):
        near = hit_times[(hit_times >= t(a) - r["harsh_near_s"]) & (hit_times <= t(b) + r["harsh_near_s"])] \
            if len(hit_times) else []
        dur = (b - a) * HOP
        sev = "high" if len(near) else "med"
        add("shout", sev, a, b,
            f"Adult shouting/yelling for {fmt_dur(dur)}" + (" with harsh words" if len(near) else ""),
            peak=round(float(shout[a:b].max()), 2), duration_s=round(dur, 1), rule="shout")

    # --- screaming
    for a, b in runs(scream, r["scream_on"], r["scream_off"], r["scream_min_s"], gap_s=3):
        dur = (b - a) * HOP
        sev = "med" if dur >= r["scream_med_s"] else "low"
        add("scream", sev, a, b, f"Screaming for {fmt_dur(dur)}",
            peak=round(float(scream[a:b].max()), 2), duration_s=round(dur, 1), rule="scream")

    # --- long quiet (possibly left alone — or nap time)
    med = float(np.median(loud_db))
    quiet = ((loud_db < med + r["quiet_rel_db"]) & (smooth(sig["speech"], 5) < r["quiet_speech_max"]) & ~said)
    quiet = smooth(quiet.astype(float), 10)
    for a, b in runs(quiet, 0.8, 0.5, r["quiet_min_min"] * 60, gap_s=20):
        dur = (b - a) * HOP
        add("quiet", "low", a, b, f"Very quiet, no voices for {fmt_dur(dur)} (nap? or left alone?)",
            duration_s=round(dur, 1), rule="quiet")

    flags = merge_flags(flags, r["merge_gap_s"])
    for f in flags:
        f["text"] = text_between(transcript, f["start"], f["end"])
    flags.sort(key=lambda f: f["start"])
    for i, f in enumerate(flags):
        f["id"] = f"{f['category']}-{int(f['start'] * 10)}"
    return flags, hits


def merge_flags(flags, gap):
    out = []
    for cat in CATEGORIES:
        items = sorted((f for f in flags if f["category"] == cat), key=lambda f: f["start"])
        for f in items:
            if cat != "quiet" and out and out[-1]["category"] == cat and f["start"] - out[-1]["end"] <= gap:
                m = out[-1]
                m["end"] = max(m["end"], f["end"])
                phrases = m["evidence"].get("phrases") or [m["evidence"].get("phrase")]
                if SEV_RANK[f["severity"]] > SEV_RANK[m["severity"]]:
                    m["severity"], m["reason"], m["evidence"] = f["severity"], f["reason"], dict(f["evidence"])
                m["count"] = m.get("count", 1) + 1
                if cat in KEYWORD_PREFIX:
                    if f["evidence"]["phrase"] not in phrases:
                        phrases.append(f["evidence"]["phrase"])
                    m["evidence"]["phrases"] = phrases
                    m["reason"] = f"{KEYWORD_PREFIX[cat]}: " + ", ".join(f"“{p}”" for p in phrases)
            else:
                out.append(dict(f))
    return out
