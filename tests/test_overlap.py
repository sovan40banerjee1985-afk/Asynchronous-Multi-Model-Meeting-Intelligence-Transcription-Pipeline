from app.domain.entities import Turn
from app.domain.overlap import contains, merge_intervals, overlap_regions, subtract_intervals


def test_merge_and_subtract():
    assert merge_intervals([(5, 7), (0, 2), (1, 3)]) == [(0, 3), (5, 7)]
    assert subtract_intervals((0, 10), [(2, 3), (5, 6)]) == [(0, 2), (3, 5), (6, 10)]
    assert subtract_intervals((0, 10), [(-1, 11)]) == []
    assert subtract_intervals((0, 10), []) == [(0, 10)]


def test_overlap_regions_only_between_different_speakers():
    turns = [Turn(0, 10, "A"), Turn(8, 14, "B"), Turn(20, 25, "A"), Turn(24, 30, "A")]
    assert overlap_regions(turns) == [(8, 10)]  # A/A overlap is not "overlapped speech"


def test_touching_turns_do_not_overlap():
    assert overlap_regions([Turn(0, 5, "A"), Turn(5, 9, "B")]) == []


def test_contains():
    r = [(1, 2), (5, 6)]
    assert contains(1.5, r) and contains(5.0, r)
    assert not contains(2.0, r) and not contains(0.5, r) and not contains(7, r)
