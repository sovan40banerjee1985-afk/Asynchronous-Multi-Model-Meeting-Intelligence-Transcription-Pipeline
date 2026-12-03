from app.domain.entities import Turn, Word
from app.domain.transcript import build_segments, fmt_time, render_lines


def words(spec, start=0.0, step=0.5, prob=0.95):
    out, t = [], start
    for w in spec.split():
        out.append(Word(t, t + step - 0.05, " " + w, prob))
        t += step
    return out


def test_fmt_time():
    assert fmt_time(65) == "01:05" and fmt_time(3725) == "1:02:05"


def test_assigns_speakers_and_names():
    ws = words("hello there everyone") + words("thanks for joining", start=10)
    turns = [Turn(0, 5, "S0"), Turn(9, 15, "S1")]
    segs, q = build_segments(ws, turns, {"S0": "Asha", "S1": None})
    assert [s.speaker for s in segs] == ["Asha", "S1"]
    assert segs[0].text == "hello there everyone"
    assert q.words == 6 and q.overlap_ratio == 0.0


def test_overlap_flagged_and_continuity():
    ws = words("one two three four five six seven eight")
    turns = [Turn(0, 4, "S0"), Turn(1, 4, "S1")]  # S1 talks over S0 for 3s
    segs, q = build_segments(ws, turns)
    assert q.overlap_ratio and q.overlap_ratio > 0.5
    assert any(s.overlap for s in segs)
    assert "[overlapping speech]" in "\n".join(render_lines(segs))


def test_low_confidence_marked():
    segs, q = build_segments(words("mumble mumble words", prob=0.3), [Turn(0, 3, "S0")])
    assert q.low_conf_ratio == 1.0
    assert render_lines(segs)[0].endswith("[low confidence]")


def test_gap_splits_segments_and_silence_snaps():
    ws = words("alpha beta") + words("gamma delta", start=6)
    segs, _ = build_segments(ws, [Turn(0, 7, "S0")])  # 'alpha beta' ends ~1s, next starts 6s -> gap 5s
    assert len(segs) == 2


def test_no_turns_gives_unknown():
    segs, _ = build_segments(words("just words"), [])
    assert segs[0].speaker == "UNKNOWN"
