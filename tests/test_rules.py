"""Rule logic on hand-made signals:  .venv/bin/python tests/test_rules.py"""
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rules  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
kws = rules.load_keywords(ROOT / "keywords_he.txt")

N = int(1800 / rules.HOP)  # 30 minutes
i = lambda sec: int(sec / rules.HOP)  # noqa: E731


def base():
    sig = {k: np.zeros(N) for k in ("cry", "shout", "scream", "impact", "impact_max", "adult", "speech", "laugh")}
    sig["speech"][:] = 0.5
    sig["adult"][:] = 0.5
    return sig, np.full(N, -40.0)


def flags_of(sig, db, transcript=()):
    fl, _ = rules.build_flags(sig, db, list(transcript), kws, cfg)
    return fl


def test_impact_then_cry_is_high():
    sig, db = base()
    db[i(100)] = -10                 # bang
    sig["impact_max"][i(100)] = 0.6
    sig["cry"][i(101):i(200)] = 0.6  # crying starts right after, ~100 s
    fl = flags_of(sig, db)
    hit = [f for f in fl if f["category"] == "hit"]
    assert hit and hit[0]["severity"] == "high", fl
    cry = [f for f in fl if f["category"] == "cry"]
    assert cry and cry[0]["severity"] == "med", cry


def test_unanswered_crying():
    sig, db = base()
    sig["adult"][i(300):i(700)] = 0
    sig["speech"][i(300):i(700)] = 0
    sig["cry"][i(300):i(700)] = 0.6  # 400 s, no adult voice
    cry = [f for f in flags_of(sig, db) if f["category"] == "cry"]
    assert cry[0]["severity"] == "high" and cry[0]["evidence"]["rule"] == "unanswered_crying", cry


def test_short_cry_ignored():
    sig, db = base()
    sig["cry"][i(50):i(70)] = 0.6    # 20 s: normal toddler crying
    assert not [f for f in flags_of(sig, db) if f["category"] == "cry"]


def test_shout_with_harsh_word_is_high_and_merged():
    sig, db = base()
    sig["shout"][i(500):i(504)] = 0.7
    sig["shout"][i(510):i(513)] = 0.7   # second burst 6 s later -> one flag
    tr = [{"start": 501, "end": 503, "text": "די כבר! תשתוק!",
           "words": [{"s": 501, "e": 501.5, "w": "די"}, {"s": 501.5, "e": 502, "w": "כבר!"},
                     {"s": 502.2, "e": 503, "w": "תשתוק!"}]}]
    fl = flags_of(sig, db, tr)
    shout = [f for f in fl if f["category"] == "shout"]
    assert len(shout) == 1 and shout[0]["severity"] == "high", shout
    harsh = [f for f in fl if f["category"] == "harsh"]
    assert len(harsh) == 1 and "תשתוק" in harsh[0]["reason"] and "די כבר" in harsh[0]["reason"], harsh


def test_device_and_concealment_categories():
    sig, db = base()
    tr = [{"start": 100, "end": 104, "text": "מה זה הדבר הזה? מישהו מקליט", "words": []},
          {"start": 300, "end": 303, "text": "אל תגידי להורים", "words": []}]
    fl = flags_of(sig, db, tr)
    cats = {f["category"]: f for f in fl}
    assert cats["device"]["severity"] == "high", fl
    assert cats["conceal"]["severity"] == "high" and "harsh" not in cats, fl


def test_hebrew_matching():
    m = rules.token_match
    assert m("ושתוק", "שתוק") == "exact"
    assert m("ארויץ", "ארביץ") == "fuzzy"          # after וו->ו normalisation
    assert m("שלום", "שתוק") is None
    assert rules.norm_he("סְתוֹם!") == ["סתומ"]


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"{len(tests)} passed")
