import json

import pytest

from app.domain.errors import PermanentJobError
from app.worker.minutes_writer import Hooks, MinutesWriter, WriterConfig

GOOD = json.dumps({"summary": "We decided to ship.", "discussion_points": ["Release"],
                   "decisions": ["Ship Friday"], "action_items": [{"action": "Write notes", "owner": "Ben"}]})


class FakeLlm:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def count_tokens(self, text):
        return len(text.split())

    def generate(self, messages, *, max_new_tokens, on_token=None):
        self.calls.append(messages)
        if on_token:
            on_token(1)
        r = self.replies.pop(0)
        return r(messages) if callable(r) else r


def lines(n, w=10):
    return [f"[00:{i:02d}-00:{i + 1:02d}] S{i % 2}: " + " ".join(f"w{i}_{j}" for j in range(w)) for i in range(n)]


def test_short_transcript_single_call_valid_json():
    llm = FakeLlm([GOOD])
    m = MinutesWriter(llm, WriterConfig(long_tokens=5000)).write(meta={"title": "T"}, speakers=["S0", "S1"], lines=lines(5))
    assert m.decisions == ["Ship Friday"] and len(llm.calls) == 1
    assert "Transcript:" in llm.calls[0][1]["content"] and "S0, S1" in llm.calls[0][1]["content"]


def test_invalid_then_repaired():
    seen = []
    llm = FakeLlm(["Sure, here you go: not json", GOOD])
    hooks = Hooks(on_invalid=seen.append)
    m = MinutesWriter(llm, WriterConfig(), hooks).write(meta={}, speakers=[], lines=lines(3))
    assert m.summary and seen == ["repaired"] and len(llm.calls) == 2
    repair = llm.calls[1]
    assert repair[-2]["role"] == "assistant" and "rejected" in repair[-1]["content"]


def test_invalid_twice_fails_permanently():
    seen = []
    llm = FakeLlm(["nope", '{"summary": ""}'])
    with pytest.raises(PermanentJobError) as e:
        MinutesWriter(llm, WriterConfig(), Hooks(on_invalid=seen.append)).write(meta={}, speakers=[], lines=lines(3))
    assert seen == ["failed"] and "transcript is still available" in str(e.value)


def test_long_transcript_is_chunked_with_context_and_rolling_notes():
    cfg = WriterConfig(long_tokens=100, chunk_tokens=60, overlap_tokens=15, chunk_max_new=50, max_new=100)
    n_chunk_calls = []

    def chunk_reply(messages):
        n_chunk_calls.append(messages[1]["content"])
        return f"- notes for call {len(n_chunk_calls)}"

    llm = FakeLlm([chunk_reply] * 30 + [GOOD])
    llm.replies = [chunk_reply] * 30 + [GOOD]
    # make the final call return GOOD: replies are consumed in order, so count chunks first
    from app.domain.chunking import chunk_lines
    n = len(chunk_lines(lines(30), llm.count_tokens, 60, 15))
    assert n > 3
    llm.replies = [chunk_reply] * n + [GOOD]
    m = MinutesWriter(llm, cfg).write(meta={}, speakers=["S0"], lines=lines(30))
    assert m.summary and len(llm.calls) == n + 1
    assert f"part 1 of {n}" in n_chunk_calls[0] and "Notes from earlier parts" not in n_chunk_calls[0]
    assert "Notes from earlier parts" in n_chunk_calls[1] and "notes for call 1" in n_chunk_calls[1]
    assert "Context repeated from the previous part" in n_chunk_calls[1]
    final = llm.calls[-1][1]["content"]
    assert "Combined notes from all parts" in final and "[Part 1]" in final


def test_cancellation_exception_propagates_untouched():
    class Boom(Exception):
        pass

    def stop(_n):
        raise Boom

    with pytest.raises(Boom):
        MinutesWriter(FakeLlm([GOOD]), WriterConfig(), Hooks(on_token=stop)).write(meta={}, speakers=[], lines=lines(2))


def test_merge_rounds_when_notes_still_too_long():
    cfg = WriterConfig(long_tokens=40, chunk_tokens=30, overlap_tokens=0, chunk_max_new=50, max_merge_rounds=3)
    big = lambda _m: "- " + " ".join(["note"] * 60)          # each chunk summary is long
    small = lambda _m: "- short"
    from app.domain.chunking import chunk_lines
    probe = FakeLlm([])
    n = len(chunk_lines(lines(12), probe.count_tokens, 30, 0))
    # n chunk calls (big), then merge calls (small) until it fits, then final
    llm = FakeLlm([big] * n + [small] * 50)
    llm.replies = [big] * n + [small] * 20
    # final call must return JSON: the last reply popped for 'final' is a `small` -> would be invalid; patch:
    orig = llm.generate

    def gen(messages, *, max_new_tokens, on_token=None):
        if "Return ONLY a JSON object" in messages[-1]["content"]:
            llm.calls.append(messages)
            return GOOD
        return orig(messages, max_new_tokens=max_new_tokens, on_token=on_token)

    llm.generate = gen
    m = MinutesWriter(llm, cfg).write(meta={}, speakers=[], lines=lines(12))
    assert m.summary
    assert any("Merge them into one" in c[1]["content"] for c in llm.calls)
