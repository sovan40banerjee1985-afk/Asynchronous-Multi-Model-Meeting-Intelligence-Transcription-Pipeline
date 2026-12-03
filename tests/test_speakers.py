import numpy as np

from app.domain.entities import Turn
from app.domain.speakers import centroid, match_speakers, pick_embedding_windows


def unit(*v):
    a = np.array(v, dtype=float)
    return a / np.linalg.norm(a)


def test_windows_exclude_overlap_and_respect_budget():
    turns = [Turn(0, 30, "A"), Turn(20, 40, "B")]
    wins = pick_embedding_windows(turns, [(20, 30)], min_len=1, max_window=15, budget=12)
    assert all(e <= 20 for _, e in wins["A"])           # A's overlapped 20-30 is excluded
    assert all(s >= 30 for s, _ in wins["B"])           # B's overlapped 20-30 is excluded
    assert sum(e - s for s, e in wins["A"]) <= 12 + 1e-9


def test_short_clean_pieces_dropped():
    wins = pick_embedding_windows([Turn(0, 3, "A")], [(0.5, 3)], min_len=1.0)
    assert wins["A"] == []


def test_centroid_is_unit_norm():
    c = centroid([unit(1, 0), unit(0.9, 0.1)])
    assert abs(np.linalg.norm(c) - 1) < 1e-9


def test_clear_match():
    cents = {"S0": unit(1, 0, 0), "S1": unit(0, 1, 0)}
    samples = {"Asha": unit(0.95, 0.05, 0), "Ben": unit(0.02, 1, 0)}
    m = match_speakers(cents, samples, threshold=0.35, margin=0.05)
    assert m["S0"].name == "Asha" and m["S1"].name == "Ben"
    assert m["S0"].reason == "matched"


def test_below_threshold_rejected():
    m = match_speakers({"S0": unit(1, 0)}, {"Asha": unit(0.2, 1)}, threshold=0.6, margin=0.0)
    assert m["S0"].name is None and m["S0"].reason == "below_threshold"


def test_ambiguous_match_rejected():
    # both samples are almost equally close to S0 -> naming either would be a coin flip
    cents = {"S0": unit(1, 0.0)}
    samples = {"Asha": unit(1, 0.10), "Ben": unit(1, -0.11)}
    m = match_speakers(cents, samples, threshold=0.3, margin=0.05)
    assert m["S0"].name is None and m["S0"].reason == "ambiguous"
    assert m["S0"].margin is not None and m["S0"].margin < 0.05


def test_two_speakers_one_name_not_both_assigned():
    cents = {"S0": unit(1, 0.05), "S1": unit(1, -0.05)}
    m = match_speakers(cents, {"Asha": unit(1, 0)}, threshold=0.3, margin=0.05)
    assert sum(1 for v in m.values() if v.name) == 0  # ambiguous from the name's side
    cents = {"S0": unit(1, 0), "S1": unit(0, 1)}
    m = match_speakers(cents, {"Asha": unit(1, 0.05)}, threshold=0.3, margin=0.05)
    assert m["S0"].name == "Asha" and m["S1"].reason == "no_sample_left"


def test_no_samples():
    m = match_speakers({"S0": unit(1, 0)}, {}, threshold=0.3, margin=0.05)
    assert m["S0"].reason == "no_samples" and m["S0"].name is None
