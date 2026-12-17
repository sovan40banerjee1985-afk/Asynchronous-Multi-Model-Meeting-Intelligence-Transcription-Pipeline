"""Regression tests: legitimate paraphrases must not be falsely rejected, hallucinations still must be.

Every judge here is a deterministic stub keyed on the evidence text it is shown. No live model is ever called.
"""
from __future__ import annotations

import logging

from app.domain.faithfulness import (
    CONTRADICTED,
    DIRECT,
    PARAPHRASE,
    REPEATS_REJECTED,
    UNSUPPORTED,
    check,
)
from app.domain.minutes import Minutes

LABELS = ["Asha", "Ben"]
T = (
    "[00:00-00:10] Asha: The marketing materials are ready.\n"
    "[00:10-00:25] Ben: Paul is sorting out the open problem with the checkout page this week.\n"
    "[00:25-00:40] Asha: Support rota is still being staffed. Do we have a backup plan for launch day?\n"
    "[00:40-00:48] Ben: I don't know yet. Let's revisit this tomorrow.\n"
    "[00:48-00:55] Asha: Sam should review the pricing page. We could also move the launch to Monday.\n"
    "[00:55-01:00] Ben: The budget is five thousand dollars.\n"
)
PAUL_SENTENCE = "Paul is sorting out the open problem with the checkout page"
# 40% lexical support (involv / outstand / resolve~fix are not in the evidence): the production-warning shape.
PAUL_CLAIM = "Paul's involvement in resolving an outstanding issue"


def judge_entailing(needle: str):
    """Entails only when the evidence it is shown contains `needle`; otherwise "neutral". Records what it saw."""
    seen: list[tuple[str, str]] = []

    def judge(claim: str, evidence: str) -> str:
        seen.append((claim, evidence))
        return "entails" if needle in evidence else "neutral"

    judge.seen = seen  # type: ignore[attr-defined]
    return judge


def one(claim, judge=None, section="summary"):
    m = Minutes(claim) if section == "summary" else Minutes("x", discussion_points=[claim])
    out, rep = check(m, T, LABELS, judge=judge)
    f = next(f for f in rep.findings if f.section == section)
    return out, rep, f


# 1 --------------------------------------------------------------------------------------------- exact wording
def test_exact_transcript_wording_passes_without_a_judge():
    _, rep, f = one("The marketing materials are ready.")
    assert f.status == DIRECT and not f.removed and f.decision == "kept" and rep.notes == []


# 2 / 11 -------------------------------------------------------------------- low-overlap paraphrase + entailment
def test_low_overlap_paraphrase_passes_when_the_judge_is_shown_the_entailing_sentence():
    # Without a judge: 40% support is "weak", and stays rejected (not a lower bar).
    _, _, f = one(PAUL_CLAIM, section="discussion")
    assert f.removed and f.status == UNSUPPORTED and 0.35 <= f.support < 0.5

    judge = judge_entailing(PAUL_SENTENCE)
    out, _, f = one(PAUL_CLAIM, judge, section="discussion")
    assert out.discussion_points == [PAUL_CLAIM]
    assert f.status == PARAPHRASE and not f.removed and f.judge == "entails"
    assert PAUL_SENTENCE in f.evidence and "marketing" not in f.evidence      # evidence is the relevant sentence
    assert "independent judge" in f.reason
    # the judge only ever saw literal transcript text
    flat = " ".join(T.split())
    assert judge.seen and all(ev.rstrip("\u2026") in flat for _, ev in judge.seen)


def test_judge_is_shown_the_best_sentence_even_when_the_lexical_window_points_elsewhere():
    judge = judge_entailing(PAUL_SENTENCE)
    check(Minutes("x", discussion_points=[PAUL_CLAIM]), T, LABELS, judge=judge)
    assert any(PAUL_SENTENCE in ev for _, ev in judge.seen)


def test_judge_is_not_consulted_when_the_claim_has_no_chance():
    judge = judge_entailing("")                       # would say entails to anything it is asked about
    _, _, f = one("The promotional kit has been wrapped up.", judge)     # ~33% support: below the borderline band
    assert f.removed and judge.seen == [] and f.judge is None


# 3 ------------------------------------------------------------------------------------------------ unsupported
def test_completely_unsupported_claim_fails_even_if_a_judge_says_entails():
    out, _, f = one("The company will hire engineers in a new office.", judge=lambda c, e: "entails")
    assert f.removed and f.status == UNSUPPORTED and out.summary.startswith("No sufficiently")


# 4 ------------------------------------------------------------------------------------------- invented person
def test_invented_person_fails_even_if_a_judge_says_entails():
    _, _, f = one("Priya is sorting out the open problem with the checkout page.", judge=lambda c, e: "entails")
    assert f.removed and "Priya" in f.reason and f.unsupported_entities == ["priya"]


def test_name_that_exists_elsewhere_cannot_be_attached_to_a_rescued_claim():
    # Sam is in the transcript, but not in the passage the judge relied on: the rescue is refused.
    claim = "Sam's involvement in resolving an outstanding issue"
    _, _, f = one(claim, judge=lambda c, e: "entails", section="discussion")
    assert f.removed and "not accepted" in f.reason


# 5 ----------------------------------------------------------------------------------------- invented number
def test_invented_number_fails_even_if_a_judge_says_entails():
    _, _, f = one("The budget is seven thousand dollars.", judge=lambda c, e: "entails")
    assert f.removed and "7" in f.unsupported_entities
    _, _, ok = one("The budget is five thousand dollars.")
    assert not ok.removed


# 6 ------------------------------------------------------------------------------------------- contradiction
def test_contradictory_statement_fails_and_a_judge_cannot_override_it():
    for judge in (None, lambda c, e: "entails"):
        _, _, f = one("The marketing materials are not ready.", judge)
        assert f.removed and f.status == CONTRADICTED
    # and a judge may veto an otherwise word-supported claim
    _, _, f = one("The marketing materials are ready.", judge=lambda c, e: "contradicts")
    assert f.removed and f.status == CONTRADICTED and f.judge == "contradicts"


# 7 --------------------------------------------------------------------------------- question is not agreement
def test_question_does_not_become_an_agreement():
    for judge in (None, lambda c, e: "entails"):
        _, _, f = one("The team agreed on a backup plan for launch day.", judge)
        assert f.removed and "question or suggestion" in f.reason


# 8 ---------------------------------------------------------------------------- suggestion is not a commitment
def test_suggestion_does_not_become_a_commitment():
    for claim in ("Sam agreed to review the pricing page.", "The team decided to move the launch to Monday.",
                  "Sam will review the pricing page."):
        for judge in (None, lambda c, e: "entails"):
            _, _, f = one(claim, judge)
            assert f.removed and "suggestion" in f.reason, claim
    _, _, f = one("Sam should review the pricing page.")          # the suggestion itself is fine to report
    assert not f.removed


def test_a_later_acceptance_turns_the_suggestion_into_a_commitment():
    t = T + "[01:00-01:05] Sam: Yes, I'll review the pricing page.\n"
    _, rep = check(Minutes("Sam agreed to review the pricing page."), t, ["Asha", "Ben", "Sam"])
    assert not rep.findings[0].removed


# 9 / 10 ---------------------------------------------------------------------------------- propagation
def test_rejected_claim_does_not_reappear_in_the_summary_and_the_legitimate_sentence_survives():
    rejected = "The finance team approved the outstanding billing issue"       # unsupported discussion point
    reworded = "The outstanding billing issue was approved by the finance team."
    m = Minutes(reworded + " The marketing materials are ready.", discussion_points=[rejected])
    out, rep = check(m, T, LABELS)
    assert out.discussion_points == []
    assert "finance" not in out.summary and out.summary == "The marketing materials are ready."
    statuses = {f.claim: f.status for f in rep.findings}
    assert statuses[reworded.rstrip(".")] in (UNSUPPORTED, REPEATS_REJECTED)


def test_restatement_of_a_rejected_commitment_is_rejected_in_other_words():
    rejected = "The team agreed on a backup plan for launch day"            # only a question in the transcript
    reworded = "It was settled that a contingency plan will exist for launch day."
    out, _ = check(Minutes(reworded, decisions=[rejected]), T, LABELS)
    assert out.decisions == [] and "contingency" not in out.summary


def test_a_rejected_claim_about_a_person_does_not_suppress_other_supported_claims_about_them():
    # Paul is in the transcript. One Paul claim is rejected (bad number); another, supported, Paul claim must stay.
    m = Minutes(
        "Paul is sorting out the open problem with the checkout page.",
        discussion_points=["Paul will fix the checkout problem within 9 days"],
    )
    out, rep = check(m, T, LABELS)
    assert out.discussion_points == []
    assert out.summary == "Paul is sorting out the open problem with the checkout page."
    assert not any(f.status == REPEATS_REJECTED for f in rep.findings)


def test_summary_is_rebuilt_from_independently_verified_points_when_every_sentence_is_rejected():
    m = Minutes(
        "Priya is leading a new hiring drive in Berlin.",
        discussion_points=["Priya's hiring drive in Berlin", "Marketing materials are ready"],
        decisions=["Launch day backup plan is still open"],
    )
    out, rep = check(m, T, LABELS)
    assert "Priya" not in out.summary and "Berlin" not in out.summary
    assert out.summary.startswith("Decisions:") and "Marketing materials are ready" in out.summary
    assert any("rebuilt" in n for n in rep.notes)
    # nothing verified anywhere -> the explicit fallback, never an invented summary
    out, _ = check(Minutes("Priya is leading a new hiring drive in Berlin."), T, LABELS)
    assert out.summary == "No sufficiently transcript-supported summary could be generated."


# 12 -------------------------------------------------------------------------- unavailable / failing judge
def test_unavailable_or_failing_judge_never_lets_unsupported_claims_pass():
    def boom(c, e):
        raise RuntimeError("model down")

    for judge in (None, boom, lambda c, e: None, lambda c, e: "garbage"):
        _, _, weak = one(PAUL_CLAIM, judge, section="discussion")
        assert weak.removed and weak.status == UNSUPPORTED and weak.judge in (None,), judge
        _, _, bad = one("The company will hire engineers in a new office.", judge)
        assert bad.removed
        _, _, good = one("The marketing materials are ready.", judge)
        assert not good.removed                                          # supported claims still pass


# diagnostics ------------------------------------------------------------------------------------------
def test_every_finding_carries_diagnostics_and_logs_do_not_contain_transcript_text(caplog):
    judge = judge_entailing("nothing matches this")
    m = Minutes("x", discussion_points=[PAUL_CLAIM, "Marketing materials are ready"])
    with caplog.at_level(logging.INFO, logger="app.domain.faithfulness"):
        _, rep = check(m, T, LABELS, judge=judge)
    removed = next(f for f in rep.findings if f.removed)
    assert removed.decision == "removed" and removed.support < 0.5 and removed.evidence
    assert removed.missing and removed.judge == "neutral" and removed.reason
    kept = next(f for f in rep.findings if not f.removed)
    assert kept.decision == "kept"
    logged = " ".join(str(v) for r in caplog.records for v in vars(r).values())
    assert "checkout" not in logged and "marketing" not in logged.lower() and "Paul" not in logged
    assert any(getattr(r, "claim_status", None) == UNSUPPORTED for r in caplog.records)