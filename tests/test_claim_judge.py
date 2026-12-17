"""The optional independent claim judge: safety wrapper, hard-rule precedence, evidence independence, runner wiring."""

from __future__ import annotations

import inspect
import re
import time
from types import SimpleNamespace

import pytest
from app.domain import faithfulness
from app.domain.claim_judge import GuardedJudge
from app.domain.faithfulness import UNSUPPORTED, check
from app.domain.minutes import Minutes
from app.infra.ml.nli_judge import verdict_from_probs
from app.worker import runner as runner_module
from app.worker.runner import JobRunner, TranscriptCheckpoint
from tests.test_faithfulness import LABELS, MARKETING, SD

# ----------------------------------------------------------------------------------------------- GuardedJudge


def guarded(inner, timeout=1.0, budget=10.0):
    return GuardedJudge(inner, timeout_seconds=timeout, budget_seconds=budget)


def test_guarded_judge_passes_valid_verdicts_and_drops_invalid_ones():
    j = guarded(lambda c, e: "entails")
    assert j("claim", "evidence") == "entails"
    assert guarded(lambda c, e: "maybe")("c", "e") is None
    assert guarded(lambda c, e: None)("c", "e") is None
    j.close()


def test_guarded_judge_error_gives_no_opinion_and_opens_the_circuit():
    calls = []

    def broken(c, e):
        calls.append(c)
        raise RuntimeError("model crashed")

    j = guarded(broken)
    assert j("a", "e") is None and j("b", "e") is None
    assert calls == ["a"]                                   # the second claim never reached the broken judge
    assert j.stats.errors == 1 and j.stats.skipped == 1
    j.close()


def test_guarded_judge_timeout_returns_quickly_and_later_claims_skip_the_judge():
    j = guarded(lambda c, e: time.sleep(1.0) or "entails", timeout=0.05)
    start = time.monotonic()
    assert j("a", "e") is None and j("b", "e") is None and j("c", "e") is None
    assert time.monotonic() - start < 0.5                   # did not wait for the hung model, nor retry it
    assert j.stats.timeouts == 1 and j.stats.skipped == 2
    j.close()


def test_guarded_judge_stops_when_the_time_budget_is_spent():
    j = guarded(lambda c, e: "neutral", budget=0.0)
    assert j("a", "e") is None and j.stats.skipped == 1 and j.stats.calls == 0
    j.close()


def test_verdict_from_probs_needs_a_confident_label():
    assert verdict_from_probs({"ENTAILMENT": 0.91, "neutral": 0.05, "contradiction": 0.04}, 0.8) == "entails"
    assert verdict_from_probs({"entailment": 0.1, "neutral": 0.05, "contradiction": 0.85}, 0.8) == "contradicts"
    assert verdict_from_probs({"entailment": 0.6, "neutral": 0.3, "contradiction": 0.1}, 0.8) == "neutral"


# -------------------------------------------------------------------------------- hard-rule precedence / evidence

BORDERLINE_COMMITMENT = "The team agreed on a backup plan for legal and finance review."


def test_a_judge_cannot_rescue_what_the_hard_rules_reject():
    # Without a judge this is simply weak (40%); a rescuing judge lifts it out of the borderline band...
    _, rep = check(Minutes(BORDERLINE_COMMITMENT), SD, LABELS)
    assert "weakly supported" in rep.findings[0].reason
    # ...but the transcript only contains a *question* about a backup plan, so the commitment rule still rejects it.
    out, rep = check(Minutes(BORDERLINE_COMMITMENT), SD, LABELS, judge=lambda c, e: "entails")
    assert rep.findings[0].status == UNSUPPORTED and "agreement or commitment" in rep.findings[0].reason
    assert out.summary.startswith("No sufficiently")
    # unseen names and numbers are likewise not rescuable
    for claim in ("Paul fixed the issue.", "The marketing push cost 40000 dollars."):
        out, rep = check(Minutes(claim), SD, LABELS, judge=lambda c, e: "entails")
        assert rep.findings[0].status == UNSUPPORTED and out.summary.startswith("No sufficiently")


def test_a_judge_may_veto_a_claim_the_word_check_accepted():
    _, rep = check(Minutes(MARKETING), SD, LABELS, judge=lambda c, e: "contradicts")
    assert rep.findings[0].removed and "independent judge" in rep.findings[0].reason


def test_judge_is_only_asked_about_the_transcript_never_about_generated_text_as_evidence():
    seen: list[tuple[str, str]] = []

    def spy(claim, evidence):
        seen.append((claim, evidence))
        return "neutral"

    marker = "ZZQ generated discussion marker"
    m = Minutes(
        "The promo launch kit was shipped to legal.",                  # borderline: reaches the judge
        discussion_points=[marker + " launch kit"],
        decisions=["Ship the promo kit"],
    )
    check(m, SD, LABELS, judge=spy)
    flat = re.sub(r"\s+", " ", SD)
    assert seen, "the borderline claim should have reached the judge"
    for claim, evidence in seen:
        assert evidence and evidence.rstrip("\u2026") in flat   # evidence is literal transcript text...
        assert marker not in evidence and "No sufficiently" not in evidence   # ...and never generated minutes text
        assert claim != evidence


# ------------------------------------------------------------------------------------------------- runner wiring


class Ctx:
    def tick(self, **_kw):
        return None

    def stage(self, *_a):
        return None

    def progress(self, *_a):
        return None


def make_runner(monkeypatch, cfg, ml):
    seen: dict = {}
    real_check = faithfulness.check

    def spy_check(minutes, transcript, labels, **kwargs):
        seen["judge"] = kwargs.get("judge")
        seen["closed_after"] = False
        return real_check(minutes, transcript, labels, **kwargs)

    monkeypatch.setattr(runner_module.faithfulness, "check", spy_check)
    runner = JobRunner.__new__(JobRunner)
    runner.cfg, runner.ml = cfg, ml
    runner._write_minutes = lambda *_a: Minutes(MARKETING)
    return runner, seen


CHECKPOINT = TranscriptCheckpoint(transcript=SD, lines=SD.strip().splitlines(), labels=LABELS, speaker_map={})
JUDGE_CFG = {"faithfulness_judge": "nli", "faithfulness_judge_timeout_seconds": 1.0, "faithfulness_judge_budget_seconds": 5.0}


def test_checkpoint_pipeline_passes_a_guarded_independent_judge(monkeypatch):
    runner, seen = make_runner(monkeypatch, SimpleNamespace(**JUDGE_CFG), SimpleNamespace(judge=lambda: lambda c, e: "neutral"))
    out = runner._pipeline_from_checkpoint(SimpleNamespace(id="a"), Ctx(), CHECKPOINT)
    assert isinstance(seen["judge"], GuardedJudge)
    assert out["minutes"].summary == MARKETING


@pytest.mark.parametrize(
    "cfg, ml",
    [
        (SimpleNamespace(), SimpleNamespace()),                                                  # setting absent
        (SimpleNamespace(faithfulness_judge="off"), SimpleNamespace(judge=lambda: pytest.fail("must not load"))),
        (SimpleNamespace(**JUDGE_CFG), SimpleNamespace(judge=lambda: None)),                     # nothing to use
    ],
)
def test_pipeline_runs_without_a_judge_when_it_is_off_or_absent(monkeypatch, cfg, ml):
    runner, seen = make_runner(monkeypatch, cfg, ml)
    out = runner._pipeline_from_checkpoint(SimpleNamespace(id="a"), Ctx(), CHECKPOINT)
    assert seen["judge"] is None and out["minutes"].summary == MARKETING


def test_a_judge_that_fails_to_load_never_fails_the_job(monkeypatch):
    def boom():
        raise OSError("model download blocked")

    runner, seen = make_runner(monkeypatch, SimpleNamespace(**JUDGE_CFG), SimpleNamespace(judge=boom))
    out = runner._pipeline_from_checkpoint(SimpleNamespace(id="a"), Ctx(), CHECKPOINT)
    assert seen["judge"] is None and out["minutes"].summary == MARKETING


def test_a_hanging_judge_does_not_block_the_job(monkeypatch):
    cfg = SimpleNamespace(**{**JUDGE_CFG, "faithfulness_judge_timeout_seconds": 0.05})
    ml = SimpleNamespace(judge=lambda: lambda c, e: time.sleep(1.0) or "entails")
    runner, _ = make_runner(monkeypatch, cfg, ml)
    runner._write_minutes = lambda *_a: Minutes("The promo launch kit was shipped to legal.")   # reaches the judge
    start = time.monotonic()
    out = runner._pipeline_from_checkpoint(SimpleNamespace(id="a"), Ctx(), CHECKPOINT)
    assert time.monotonic() - start < 0.5
    assert out["minutes"].summary.startswith("No sufficiently")                                  # rules alone decided


def test_both_pipeline_paths_validate_through_the_single_judge_aware_helper():
    # The audio pipeline needs the whole ML stack to execute, so assert its wiring structurally instead.
    for name in ("_pipeline_from_checkpoint", "_pipeline_from_audio"):
        src = inspect.getsource(getattr(JobRunner, name))
        assert "self._check_faithfulness(" in src and "faithfulness.check(" not in src, name
    assert "judge=judge" in inspect.getsource(JobRunner._check_faithfulness)
