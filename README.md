# Recording review: kindergarten red-flag finder

Analyses a long audio recording **entirely on this Mac** and shows a dashboard with
a timeline of the day, where moments worth listening to are flagged:

| Lane | What triggers it |
|---|---|
| Possible hit | sharp impact / sudden loud sound, **high** if crying starts within ~4 s |
| Shouting | adult shout / yell detected; **high** if harsh words are said nearby |
| Harsh words | Hebrew phrases from `keywords_he.txt` found in the transcript |
| Crying | crying ≥ 1 min, or ≥ 2 min with almost no adult voice nearby |
| Screaming | screaming ≥ 1.5 s |
| Quiet / alone | ≥ 10 min with no voices (often nap time, so it's low severity) |
| Device noticed? | staff talk that may be about the recorder ("מה זה הדבר הזה", "מישהו מקליט" …) |
| Hiding from parents? | phrases like "אל תגידי להורים", "שלא ידעו", "אין פה מצלמות" |

The timeline also shows a **spectrum** (spectrogram): brighter = more sound at that pitch.

## Use

```bash
./setup.sh                                                   # once (~5 min, downloads ~2 GB of models)
.venv/bin/python analyze.py ~/Downloads/recording.m4a --start 07:45
.venv/bin/python server.py out/recording                     # opens http://localhost:8765
```

- `--start HH:MM` is the clock time the recording started, so the timeline shows real times.
  Without it, the time is taken from the file name (e.g. `20260912154430.WAV`) or metadata. Recorder clocks
  are often wrong; check that the timeline matches drop-off and pick-up.
- `--range 07:40-10:45` analyses only that part (clips are still cut from the original file).
- Speech-to-text uses ivrit.ai's full `whisper-large-v3` (most accurate Hebrew model), at roughly
  1.5× real time, so 3 hours of audio takes about 2 hours. Speech regions come from the sound detector, not
  Silero VAD, which discards most speech in muffled body-worn recordings. Known Whisper inventions on noise
  (parliament phrases, a lone "תודה רבה", repeated words) are filtered out. Add `--skip-transcribe` for a
  ~10-minute first pass that skips the harsh-words detection.
- Edit `config.yaml` (thresholds) or `keywords_he.txt` (phrases), then re-run `analyze.py`.
  Only the rules re-run, which takes seconds.

## In the dashboard

- **Timeline**: scroll to zoom, drag to pan, click a coloured block to play it. The top strip is the whole day;
  drag on it to zoom into a range.
- **Events**: filter by type or severity. For each one: play, mark *Confirmed / Unsure / False alarm*,
  add notes, and download a WAV clip (±15 s, cut from the original file). Reviews save to `out/<name>/review.json`.
- **Transcript**: right-to-left Hebrew, synced to playback, searchable. Lines with harsh words are marked.
- **Boost** makes muffled voices louder. **Export CSV** and **Printable report** list the events with
  times, notes and the SHA-256 of the original file.
- Keys: Space play · J / K previous / next flag · ← → 5 s (Shift = 30 s) · 1 / 2 / 3 mark the selected event.

## Accuracy

Flags are leads, not verdicts. Expect false alarms, such as other children crying, toys banging, or
play-time noise. Expect misses too: speech recognition in a noisy room under clothing is imperfect.
Listen to every flag yourself.

## Tests

```bash
.venv/bin/python tests/test_rules.py          # rule logic
tests/make_fixture.sh && .venv/bin/python analyze.py tests/fixture.wav --start 08:00 \
  --config tests/config_test.yaml --out out/fixture   # end-to-end on synthetic audio
```
