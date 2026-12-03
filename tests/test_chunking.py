from app.domain.chunking import chunk_lines, split_long_line


def count(s: str) -> int:
    return len(s.split())


def mk(n, w=10):
    return [f"[00:{i:02d}-00:{i + 1:02d}] S{i % 2}: " + " ".join(f"w{i}_{j}" for j in range(w)) for i in range(n)]


def test_single_chunk_when_small():
    ch = chunk_lines(mk(3), count, max_tokens=500, overlap_tokens=50)
    assert len(ch) == 1 and ch[0].new_from == 0


def test_chunks_respect_budget_and_cover_everything_once():
    lines = mk(40)
    ch = chunk_lines(lines, count, max_tokens=120, overlap_tokens=30)
    assert len(ch) > 3
    new = [ln for c in ch for ln in c.new]
    assert new == lines                                   # every line is "new" exactly once
    assert all(sum(count(x) + 1 for x in c.lines) <= 120 + 12 for c in ch)


def test_overlap_context_repeats_previous_tail():
    lines = mk(40)
    ch = chunk_lines(lines, count, max_tokens=120, overlap_tokens=30)
    for prev, cur in zip(ch, ch[1:], strict=False):
        assert cur.new_from >= 1
        assert cur.context == prev.lines[-cur.new_from:]


def test_no_overlap_when_disabled():
    ch = chunk_lines(mk(40), count, max_tokens=120, overlap_tokens=0)
    assert all(c.new_from == 0 for c in ch)


def test_oversized_line_is_split_with_prefix_kept():
    long = "[00:00-01:00] S0: " + " ".join(["Sentence number %d is here." % i for i in range(60)])
    parts = split_long_line(long, count, 40)
    assert len(parts) > 1 and all(p.startswith("[00:00-01:00] S0: ") for p in parts)
    assert all(count(p) <= 40 for p in parts)
    assert chunk_lines([long], count, 40, 0)  # and chunking terminates
