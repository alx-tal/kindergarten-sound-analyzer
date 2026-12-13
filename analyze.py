#!/usr/bin/env python3
"""Analyse a long recording and write out/<name>/analysis.json for the dashboard.

    .venv/bin/python analyze.py ~/Downloads/recording.m4a --start 07:45

Stages are cached in out/<name>/cache, so re-running after editing config.yaml
or keywords_he.txt only re-runs the (fast) rules. Nothing leaves this computer.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml
from tqdm import tqdm

import rules

ROOT = Path(__file__).resolve().parent
FINE_HOP = 0.05          # peaks.bin resolution (s)
HOP = rules.HOP          # signal grid (s)

HALLUCINATIONS = {"תודה רבה", "תודה", "תודה רבה תודה רבה", "תודה רבה לכם", "תודה רבה לך", "תודה שצפיתם", "כתוביות", "תמלול", "שלום", "ביי"}
KNESSET = ("הכנסת", "הצעת חוק", "הצעת החוק", "סדר היום", "סדר-היום", "יושב ראש", "יושב-ראש", "היושב",
           "נצביע", "הצבעה", "חבר הכנסת", "חברת הכנסת", "כתוביות", "תורגם", "תמלול",
           "ועדת", "השתתף", "בקריאה", "ראש הממשלה", "אזרחי ישראל", "מפלגת", "בפניכם",
           "תודה רבה לכל", "תודה רבה לכם, ול", "פרסומת")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def ffprobe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", str(path)],
        capture_output=True, text=True, check=True).stdout
    return json.loads(out)["format"]


# ---------------------------------------------------------------- stage 1: ingest

def stage_ingest(src, out, cache, args):
    meta_path = cache / "ingest.json"
    if meta_path.exists() and "ingest" not in args.force:
        meta = json.loads(meta_path.read_text())
    else:
        log("Hashing original file (SHA-256)…")
        h = hashlib.sha256()
        with open(src, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        fmt = ffprobe(src)
        duration = float(fmt["duration"])
        created = (fmt.get("tags") or {}).get("creation_time")
        meta = {
            "file": src.name, "path": str(src), "sha256": h.hexdigest(),
            "size_bytes": src.stat().st_size, "duration": duration,
            "creation_time_tag": created, "mtime": src.stat().st_mtime,
        }
        meta_path.write_text(json.dumps(meta, indent=2))
    return meta


def stage_decode(src, out, cache, args, meta, rng):
    """Decode (only the analysed range of) the original into analysis WAVs and a playback copy."""
    need = [p for p in (cache / "a16.wav", cache / "a32.wav", out / "audio.m4a") if not p.exists()]
    stages_need_wav = not ((cache / "sed.npz").exists() and (cache / "loudness.npy").exists() and (cache / "spec.npy").exists()
                           and ((cache / "transcript.json").exists() or args.skip_transcribe)) or bool(args.force)
    if need and (stages_need_wav or not (out / "audio.m4a").exists()):
        log(f"Decoding audio with ffmpeg ({rules.fmt_dur(rng[1] - rng[0])})…")
        cmd = ["ffmpeg", "-v", "error", "-stats", "-y", "-ss", f"{rng[0]:.3f}", "-to", f"{rng[1]:.3f}",
               "-i", str(src), "-vn",
               "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(cache / "a16.wav"),
               "-ac", "1", "-ar", "32000", "-c:a", "pcm_s16le", str(cache / "a32.wav"),
               "-ac", "1", "-c:a", "aac", "-b:a", "64k", "-movflags", "+faststart", str(out / "audio.m4a")]
        subprocess.run(cmd, check=True)


def parse_range(text, start, duration):
    """'07:40-10:45' (clock times) -> (offset_from, offset_to) seconds into the file."""
    if not text:
        return 0.0, duration
    out = []
    for part in text.split("-"):
        hms = [int(x) for x in part.strip().split(":")] + [0, 0]
        t = dt.datetime.combine(start.date(), dt.time(hms[0], hms[1], hms[2]))
        out.append(min(max(0.0, (t - start).total_seconds()), duration))
    if out[1] <= out[0]:
        sys.exit(f"--range {text} is outside the recording ({start:%H:%M:%S} + {rules.fmt_dur(duration)})")
    return out[0], out[1]


def clock_start(meta, args):
    """Wall-clock time at t=0 of the recording, as a local naive datetime."""
    named = re.search(r"(20\d{2})(\d{2})(\d{2})[_\-T ]?(\d{2})(\d{2})(\d{2})", Path(meta["file"]).stem)
    if args.start:
        day = dt.date.fromisoformat(args.date) if args.date else \
            dt.datetime(*map(int, named.groups()[:3])).date() if named else \
            dt.datetime.fromtimestamp(meta["mtime"]).date()
        parts = [int(p) for p in args.start.split(":")] + [0, 0]
        return dt.datetime.combine(day, dt.time(parts[0], parts[1], parts[2])), "manual"
    if named:  # voice recorders name files like 20260912154430.WAV
        try:
            return dt.datetime(*map(int, named.groups())), "file name"
        except ValueError:
            pass
    if meta.get("creation_time_tag"):
        try:
            ct = dt.datetime.fromisoformat(meta["creation_time_tag"].replace("Z", "+00:00"))
            if ct.year > 2000:
                return ct.astimezone().replace(tzinfo=None), "file metadata"
        except ValueError:
            pass
    end = dt.datetime.fromtimestamp(meta["mtime"])
    return end - dt.timedelta(seconds=meta["duration"]), "file modified time − duration"


# ---------------------------------------------------------------- stage 2: loudness

def stage_loudness(cache, args):
    p = cache / "loudness.npy"
    if p.exists() and "loudness" not in args.force:
        return np.load(p)
    log("Measuring loudness…")
    n = int(16000 * FINE_HOP)
    vals = []
    info = sf.info(cache / "a16.wav")
    with tqdm(total=info.frames, unit="smp", unit_scale=True, desc="loudness") as bar:
        for block in sf.blocks(cache / "a16.wav", blocksize=n * 2000, dtype="float32"):
            m = len(block) // n * n
            if m:
                fr = block[:m].reshape(-1, n)
                vals.append(np.mean(fr ** 2, axis=1))
            if len(block) - m:
                vals.append(np.array([np.mean(block[m:] ** 2)]))
            bar.update(len(block))
    power = np.concatenate(vals)
    np.save(p, power)
    return power


def loud_grid(power):
    k = int(round(HOP / FINE_HOP))
    m = len(power) // k * k
    p = power[:m].reshape(-1, k).mean(axis=1)
    if len(power) > m:
        p = np.append(p, power[m:].mean())
    return 10 * np.log10(p + 1e-10)


# ---------------------------------------------------------------- stage 2b: spectrogram

SPEC_HOP = 0.1
SPEC_BINS = 64
SPEC_FMIN, SPEC_FMAX = 50, 8000


def stage_spectrogram(cache, args):
    """Log-mel spectrogram (64 bands, 0.1 s columns) for the dashboard."""
    p = cache / "spec.npy"
    if p.exists() and "spectrogram" not in args.force:
        return np.load(p)
    import librosa
    log("Computing spectrogram…")
    sr, hop, n_fft = 16000, int(16000 * SPEC_HOP), 1024
    mel = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=SPEC_BINS, fmin=SPEC_FMIN, fmax=SPEC_FMAX).astype(np.float32)
    win = np.hanning(n_fft).astype(np.float32)
    cols = []
    with sf.SoundFile(cache / "a16.wav") as f:
        total = int(np.ceil(f.frames / hop))
        per_block = 3000
        for c0 in tqdm(range(0, total, per_block), unit="block", desc="spectrogram"):
            n = min(per_block, total - c0)
            start = c0 * hop - n_fft // 2
            f.seek(max(0, start))
            x = f.read(n * hop + n_fft, dtype="float32")
            if start < 0:
                x = np.concatenate([np.zeros(-start, np.float32), x])
            need = (n - 1) * hop + n_fft
            if len(x) < need:
                x = np.pad(x, (0, need - len(x)))
            frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop][:n] * win
            power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
            cols.append(10 * np.log10(power @ mel.T + 1e-10).astype(np.float16))
    spec = np.concatenate(cols)
    np.save(p, spec)
    return spec


def write_spec(spec, out):
    lo, hi = np.percentile(spec.astype(np.float32), [2, 99.7])
    q = np.clip((spec.astype(np.float32) - lo) / max(hi - lo, 1e-3) * 255, 0, 255).astype(np.uint8)
    q.tofile(out / "spec.bin")  # row-major: [frame][band], low band first
    return {"hop": SPEC_HOP, "bins": SPEC_BINS, "fmin": SPEC_FMIN, "fmax": SPEC_FMAX,
            "frames": int(len(q)), "db_range": [round(float(lo), 1), round(float(hi), 1)]}


# ---------------------------------------------------------------- stage 3: sound events

def stage_sed(cache, cfg, args):
    p = cache / "sed.npz"
    if p.exists() and "sed" not in args.force:
        d = np.load(p, allow_pickle=True)
        return d["mean"].astype(np.float32), d["max"].astype(np.float32), list(d["labels"])

    import torch
    from panns_inference.models import Cnn14_DecisionLevelMax
    from panns_inference import labels

    ckpt = Path.home() / "panns_data" / "Cnn14_DecisionLevelMax.pth"
    model = Cnn14_DecisionLevelMax(sample_rate=32000, window_size=1024, hop_size=320,
                                   mel_bins=64, fmin=50, fmax=14000, classes_num=527)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["model"])
    model.eval()
    want = cfg["sed"]["device"]
    device = "mps" if want in ("auto", "mps") and torch.backends.mps.is_available() else "cpu"
    model.to(device)
    log(f"Detecting sound events (PANNs CNN14 on {device})…")

    sr, chunk_s = 32000, 10
    chunk = sr * chunk_s
    bins_per_chunk = int(chunk_s / HOP)
    info = sf.info(cache / "a32.wav")
    total_bins = int(np.ceil(info.frames / sr / HOP))
    means, maxes = [], []
    batch = []

    def run(batch):
        x = torch.from_numpy(np.stack(batch)).to(device)
        with torch.no_grad():
            fw = model(x)["framewise_output"].float().cpu().numpy()  # (B, frames, 527)
        frames = fw.shape[1] // bins_per_chunk * bins_per_chunk
        fw = fw[:, :frames].reshape(len(batch), bins_per_chunk, -1, 527)
        means.append(fw.mean(axis=2).reshape(-1, 527))
        maxes.append(fw.max(axis=2).reshape(-1, 527))

    with tqdm(total=info.frames // chunk + 1, unit="chunk", desc="sound events") as bar:
        for block in sf.blocks(cache / "a32.wav", blocksize=chunk, dtype="float32"):
            if len(block) < chunk:
                block = np.pad(block, (0, chunk - len(block)))
            batch.append(block)
            if len(batch) == cfg["sed"]["batch"]:
                run(batch); bar.update(len(batch)); batch = []
        if batch:
            run(batch); bar.update(len(batch))

    mean = np.concatenate(means)[:total_bins]
    mx = np.concatenate(maxes)[:total_bins]
    np.savez_compressed(p, mean=mean.astype(np.float16), max=mx.astype(np.float16), labels=np.array(labels))
    return mean, mx, list(labels)


def group_signals(mean, mx, labels, cfg, n):
    idx = {l: i for i, l in enumerate(labels)}
    sig = {}
    for g, names in cfg["groups"].items():
        cols = [idx[nm] for nm in names if nm in idx]
        missing = [nm for nm in names if nm not in idx]
        if missing:
            log(f"warning: unknown AudioSet classes in group {g}: {missing}")
        sig[g] = mean[:, cols].max(axis=1) if cols else np.zeros(len(mean))
        if g == "impact":
            sig["impact_max"] = mx[:, cols].max(axis=1) if cols else np.zeros(len(mean))
    for k in sig:  # align to loudness grid
        v = sig[k][:n]
        sig[k] = np.pad(v, (0, n - len(v)))
    return sig


# ---------------------------------------------------------------- stage 4: transcription

def tighten(segments):
    """Segment start/end from whisper+VAD can drift across long silences;
    word timestamps are more reliable, so derive spans from them and split a
    segment wherever its words are more than a few seconds apart."""
    out = []
    for s in segments:
        words = s.get("words") or []
        if not words:
            out.append(s)
            continue
        groups = [[words[0]]]
        for w in words[1:]:
            if w["s"] - groups[-1][-1]["e"] > 3.0:
                groups.append([])
            groups[-1].append(w)
        for g in groups:
            out.append({**s, "start": g[0]["s"], "end": g[-1]["e"], "words": g,
                        "text": "".join(w["w"] for w in g).strip()})
    out.sort(key=lambda s: s["start"])
    return out


def speech_regions(score, hop, on, pad=0.3, gap=1.0):
    """Speech regions (s) from a per-bin speech score; used instead of Silero VAD,
    which rejects most speech in loud, muffled body-worn recordings."""
    regs, i, n = [], 0, len(score)
    while i < n:
        if score[i] >= on:
            j = i
            while j < n and score[j] >= on:
                j += 1
            a, b = max(0.0, i * hop - pad), j * hop + pad
            if regs and a - regs[-1][1] < gap:
                regs[-1][1] = b
            else:
                regs.append([a, b])
            i = j
        else:
            i += 1
    return regs


def is_hallucination(seg):
    """Whisper (esp. ivrit.ai, trained partly on Knesset sessions) invents text on noise."""
    text = seg["text"].strip()
    bare = text.strip(" .!?,-\u202b\u202a")
    if not bare or seg["cr"] > 2.4:
        return "empty/repetitive"
    if bare in HALLUCINATIONS:
        return "stock phrase"
    if any(k in text for k in KNESSET):
        return "parliament phrase"
    toks = bare.split()
    if len(toks) >= 6 and len(set(toks)) / len(toks) < 0.35:
        return "repetition"
    if seg["nsp"] > 0.6 and seg["lp"] < -0.8:
        return "no speech"
    return None


def stage_transcribe(cache, cfg, args, speech_score):
    raw = _transcribe(cache, cfg, args, speech_score)
    kept = [s for s in raw if not is_hallucination(s)]
    if raw:
        log(f"Transcript: kept {len(kept)} of {len(raw)} segments ({len(raw) - len(kept)} filtered as likely hallucinations)")
    return tighten(kept)


def _transcribe(cache, cfg, args, speech_score):
    p = cache / "transcript.json"
    state = json.loads(p.read_text()) if p.exists() and "transcribe" not in args.force else {"done": [], "segments": []}
    if args.skip_transcribe:
        return state["segments"]

    wc = cfg["whisper"]
    info = sf.info(cache / "a16.wav") if (cache / "a16.wav").exists() else None
    if info is None:
        return state["segments"]
    sr = 16000
    total_s = info.frames / sr
    chunk_s = wc["chunk_minutes"] * 60
    n_chunks = int(np.ceil(total_s / chunk_s))
    todo = [i for i in range(n_chunks) if i not in state["done"]]
    if not todo:
        return state["segments"]
    use_sed = wc.get("speech_detector", "sed") == "sed"
    regions = speech_regions(speech_score, HOP, wc.get("sed_speech_on", 0.25)) if use_sed else None
    if use_sed:
        log(f"Speech regions from sound detector: {len(regions)} ({rules.fmt_dur(sum(b - a for a, b in regions))} of speech)")

    from faster_whisper import WhisperModel
    try:
        model = WhisperModel(wc["model"], device="cpu", compute_type=wc["compute_type"], cpu_threads=os.cpu_count())
        state["model"] = wc["model"]
    except Exception as e:  # model missing / offline
        log(f"Could not load {wc['model']} ({e}); falling back to large-v3-turbo")
        model = WhisperModel("large-v3-turbo", device="cpu", compute_type=wc["compute_type"], cpu_threads=os.cpu_count())
        state["model"] = "large-v3-turbo"
    log(f"Transcribing speech ({state['model']}, {len(todo)} × {wc['chunk_minutes']} min chunks)…")

    common = dict(language=wc["language"], beam_size=wc["beam_size"], word_timestamps=True,
                  condition_on_previous_text=False, temperature=0.0,
                  no_repeat_ngram_size=3, repetition_penalty=1.1)
    with sf.SoundFile(cache / "a16.wav") as f:
        for ci in tqdm(todo, unit="chunk", desc="transcribe"):
            t0 = ci * chunk_s
            if use_sed:
                # each region belongs to the chunk it starts in; read far enough to finish it
                regs = [r for r in regions if t0 <= r[0] < t0 + chunk_s]
                if not regs:
                    state["done"].append(ci)
                    continue
                t1 = min(total_s, max(t0 + chunk_s, regs[-1][1]))
                f.seek(int(t0 * sr))
                audio = f.read(int((t1 - t0) * sr), dtype="float32")
                clips = [round(x - t0, 2) for r in regs for x in (r[0], min(r[1], t1))]
                segs, _ = model.transcribe(audio, vad_filter=False, clip_timestamps=clips, **common)
            else:
                f.seek(int(t0 * sr))
                audio = f.read(int(chunk_s * sr), dtype="float32")
                segs, _ = model.transcribe(audio, vad_filter=True, vad_parameters={
                    "min_silence_duration_ms": 500, "threshold": wc.get("vad_threshold", 0.5)}, **common)
            for s in segs:
                if not s.text.strip():
                    continue
                state["segments"].append({
                    "start": round(t0 + s.start, 2), "end": round(t0 + s.end, 2), "text": s.text.strip(),
                    "conf": round(float(np.exp(s.avg_logprob)), 2), "lp": round(s.avg_logprob, 2),
                    "cr": round(s.compression_ratio, 2), "nsp": round(s.no_speech_prob, 2),
                    "words": [{"s": round(t0 + w.start, 2), "e": round(t0 + w.end, 2), "w": w.word}
                              for w in (s.words or [])],
                })
            state["done"].append(ci)
            state["segments"].sort(key=lambda s: s["start"])
            p.write_text(json.dumps(state, ensure_ascii=False))
    return state["segments"]


def add_manual_flags(flags, path, start, transcript):
    """Moments a reviewer marked by hand (clock times), shown in the 'Worth a listen' lane."""
    if not path.exists():
        return flags
    for m in json.loads(path.read_text()):
        hms = [int(x) for x in m["at"].split(":")] + [0]
        t = (dt.datetime.combine(start.date(), dt.time(*hms[:3])) - start).total_seconds()
        f = {"category": "listen", "severity": m.get("severity", "low"), "start": round(t, 2),
             "end": round(t + m.get("dur", 20), 2), "reason": m["reason"],
             "evidence": {"rule": "reviewer note"}}
        f["text"] = rules.text_between(transcript, f["start"], f["end"], pad=0.5)
        f["id"] = f"listen-{int(t * 10)}"
        flags.append(f)
    return sorted(flags, key=lambda f: f["start"])


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path)
    ap.add_argument("--start", help="clock time when recording started, HH:MM[:SS]")
    ap.add_argument("--date", help="recording date YYYY-MM-DD (default: file date)")
    ap.add_argument("--range", help="analyse only this clock-time range, e.g. 07:40-10:45")
    ap.add_argument("--out", type=Path, help="output folder (default out/<file name>)")
    ap.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    ap.add_argument("--keywords", type=Path, default=ROOT / "keywords_he.txt")
    ap.add_argument("--skip-transcribe", action="store_true", help="fast run without speech-to-text")
    ap.add_argument("--force", nargs="*", default=[], choices=["ingest", "loudness", "spectrogram", "sed", "transcribe"])
    ap.add_argument("--keep-wav", action="store_true", help="keep decoded WAVs in cache")
    args = ap.parse_args()

    src = args.input.expanduser().resolve()
    if not src.exists():
        sys.exit(f"Not found: {src}")
    cfg = yaml.safe_load(args.config.read_text())
    out = (args.out or ROOT / "out" / src.stem).resolve()
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    meta = stage_ingest(src, out, cache, args)
    start, start_src = clock_start(meta, args)
    rng = parse_range(args.range, start, meta["duration"])
    stage_decode(src, out, cache, args, meta, rng)
    start += dt.timedelta(seconds=rng[0])
    power = stage_loudness(cache, args)
    spec = stage_spectrogram(cache, args)
    loud_db = loud_grid(power)
    n = len(loud_db)
    mean, mx, labels = stage_sed(cache, cfg, args)
    sig = group_signals(mean, mx, labels, cfg, n)
    transcript = stage_transcribe(cache, cfg, args, np.maximum(sig["speech"], sig["adult"]))

    log("Applying red-flag rules…")
    keywords = rules.load_keywords(args.keywords)
    flags, hits = rules.build_flags(sig, loud_db, transcript, keywords, cfg)
    flags = add_manual_flags(flags, out / "manual_flags.json", start, transcript)

    # peaks for the zoomed waveform: uint8 of dBFS in [-80, 0] -> [0, 240]
    fine_db = 10 * np.log10(power + 1e-10)
    np.clip((fine_db + 80) * 3, 0, 240).astype(np.uint8).tofile(out / "peaks.bin")
    spec_meta = write_spec(spec, out)

    tmeta = json.loads((cache / "transcript.json").read_text()) if (cache / "transcript.json").exists() else {}
    result = {
        "meta": {
            **{k: meta[k] for k in ("file", "path", "sha256", "size_bytes")},
            "duration": round(rng[1] - rng[0], 3), "source_offset": rng[0], "source_duration": meta["duration"],
            "start_clock": start.isoformat(timespec="seconds"), "start_source": start_src,
            "hop": HOP, "peaks_hop": FINE_HOP, "spec": spec_meta,
            "transcribed": not args.skip_transcribe and bool(tmeta.get("segments") is not None),
            "models": {"sound_events": "PANNs Cnn14_DecisionLevelMax (AudioSet)",
                       "speech": tmeta.get("model", "—")},
            "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        },
        "categories": rules.CATEGORIES,
        "signals": {
            "loud_db": np.round(loud_db, 1).tolist(),
            **{k: np.round(np.clip(sig[k], 0, 1) * 100).astype(int).tolist()
               for k in ("cry", "shout", "scream", "impact_max", "adult", "speech", "laugh")},
        },
        "flags": flags,
        "hits": hits,
        "transcript": [{k: s[k] for k in ("start", "end", "text", "conf")} for s in transcript],
    }
    (out / "analysis.json").write_text(json.dumps(result, ensure_ascii=False))

    if not args.keep_wav and (args.skip_transcribe is False):
        for w in ("a16.wav", "a32.wav"):
            (cache / w).unlink(missing_ok=True)

    counts = {s: sum(f["severity"] == s for f in flags) for s in ("high", "med", "low")}
    log(f"Done: {len(flags)} flags (high {counts['high']}, medium {counts['med']}, low {counts['low']}), "
        f"{len(transcript)} transcript lines.")
    log(f"Analysed {start:%Y-%m-%d %H:%M:%S} + {rules.fmt_dur(rng[1] - rng[0])} "
        f"(clock from {start_src}; use --start HH:MM to correct).")
    print(f"\nOpen the dashboard:\n  .venv/bin/python server.py \"{out}\"")


if __name__ == "__main__":
    main()
