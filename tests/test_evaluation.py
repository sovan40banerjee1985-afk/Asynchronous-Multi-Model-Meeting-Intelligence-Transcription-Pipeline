import pytest

from app.domain.entities import Turn
from app.domain.evaluation import (
    GoldActionItem, GoldCase, IdTrial, aggregate, decide, diarization_error_rate, evaluate_identification,
    match_items, parse_rttm, pick_operating_point, score_case, sweep, token_f1,
)
from app.domain.minutes import ActionItem, Minutes

T = Turn


# ------------------------------------------------------------------ diarization error rate
def test_der_perfect_and_label_permutation_is_free():
    ref = [T(0, 10, "A"), T(10, 20, "B")]
    assert diarization_error_rate(ref, ref).der == 0.0
    swapped = [T(0, 10, "X"), T(10, 20, "Y")]
    r = diarization_error_rate(ref, [T(0, 10, "Y"), T(10, 20, "X")])
    assert r.der == 0.0 and r.mapping == {"A": "Y", "B": "X"}
    assert diarization_error_rate(ref, swapped).der == 0.0


def test_der_components():
    ref = [T(0, 10, "A"), T(10, 20, "B")]
    missed = diarization_error_rate(ref, [T(0, 10, "A")])                 # B never found
    assert abs(missed.der - 0.5) < 0.01 and abs(missed.missed - 10) < 0.1
    fa = diarization_error_rate(ref, [*ref, T(20, 25, "A")])              # speech where there is none
    assert abs(fa.false_alarm - 5) < 0.1 and abs(fa.der - 0.25) < 0.01
    conf = diarization_error_rate(ref, [T(0, 20, "A")])                   # one speaker for two: half is confused
    assert abs(conf.confusion - 10) < 0.1 and abs(conf.der - 0.5) < 0.01


def test_der_handles_overlap_and_collar():
    ref = [T(0, 10, "A"), T(5, 15, "B")]                                   # 5 s of overlap
    assert diarization_error_rate(ref, ref).der == 0.0
    one = diarization_error_rate(ref, [T(0, 10, "A"), T(10, 15, "B")])     # hypothesis misses B during the overlap
    assert abs(one.missed - 5) < 0.1
    # a boundary that is 0.2 s late is forgiven by a 0.25 s collar but not without one
    ref2 = [T(0, 10, "A"), T(10, 20, "B")]
    hyp2 = [T(0, 10.2, "A"), T(10.2, 20, "B")]
    assert diarization_error_rate(ref2, hyp2).der > 0.005
    assert diarization_error_rate(ref2, hyp2, collar=0.25).der == 0.0


def test_der_rejects_empty_reference_and_parses_rttm():
    with pytest.raises(ValueError):
        diarization_error_rate([], [T(0, 1, "A")])
    rttm = "SPEAKER m1 1 0.50 3.25 <NA> <NA> alice <NA> <NA>\nSPEAKER m1 1 4.00 1.00 <NA> <NA> bob <NA> <NA>\n"
    assert parse_rttm(rttm) == [T(0.5, 3.75, "alice"), T(4.0, 5.0, "bob")]


# ------------------------------------------------------------------ speaker identification
def trials():
    return [
        IdTrial("asha", {"asha": 0.80, "ben": 0.10}), IdTrial("asha", {"asha": 0.55, "ben": 0.50}),   # clear, ambiguous
        IdTrial("ben", {"asha": 0.60, "ben": 0.30}),                                                  # confidently wrong
        IdTrial("ben", {"asha": 0.05, "ben": 0.70}),
        IdTrial(None, {"asha": 0.20, "ben": 0.15}), IdTrial(None, {"asha": 0.62, "ben": 0.10}),       # open-set
    ]


def test_decide_rule():
    assert decide({"a": 0.9, "b": 0.1}, 0.35, 0.05) == ("a", "matched")
    assert decide({"a": 0.2}, 0.35, 0.05) == (None, "below_threshold")
    assert decide({"a": 0.5, "b": 0.48}, 0.35, 0.05) == (None, "ambiguous")
    assert decide({}, 0.35, 0.05) == (None, "no_samples")


def test_report_counts_wrong_names_and_false_accepts_separately():
    r = evaluate_identification(trials(), threshold=0.35, margin=0.0)
    assert (r.correct, r.wrong, r.unmatched) == (3, 1, 0)         # the ambiguous 0.55/0.50 trial is right by luck
    assert r.false_accepts == 1 and r.correct_rejects == 1
    assert r.confusion == {"ben->asha": 1, "(not enrolled)->asha": 1}
    assert abs(r.harmful_rate - 2 / 6) < 1e-9


def test_margin_trades_coverage_for_safety():
    loose = evaluate_identification(trials(), 0.35, 0.0)
    strict = evaluate_identification(trials(), 0.35, 0.1)
    assert strict.unmatched > loose.unmatched                       # ambiguous trial now left unnamed
    assert strict.wrong <= loose.wrong


def test_higher_threshold_removes_false_accept():
    r = evaluate_identification(trials(), 0.7, 0.0)
    assert r.false_accepts == 0 and r.wrong == 0                    # 0.62 and 0.60 no longer clear the bar


def test_pick_operating_point_respects_budget_or_returns_none():
    grid = sweep(trials(), [0.3, 0.5, 0.7, 0.9], [0.0, 0.05, 0.1, 0.2])
    best = pick_operating_point(grid, max_harmful_rate=0.0)
    assert best is not None and best.harmful_rate == 0.0 and best.correct >= 1
    assert all(r.harmful_rate > 0 or r.correct_rate <= best.correct_rate for r in grid)
    hopeless = [IdTrial("a", {"a": 0.4, "b": 0.9})] * 5             # the embedding prefers the wrong person
    assert pick_operating_point(sweep(hopeless, [0.1, 0.5], [0.0]), 0.01) is None


# ------------------------------------------------------------------ minutes scoring
GOLD = GoldCase(
    id="g", attendees=["Asha", "Ben"], decisions=["Launch the dashboard on Friday the twelfth"],
    action_items=[GoldActionItem("Send the final screenshots to Chen", "Ben", "Wednesday"),
                  GoldActionItem("Fix the export bugs", "Ben", "Not stated")],
    traps=["Offer a thirty day free trial"])


def minutes(decisions=(), actions=()):
    return Minutes(summary="s", decisions=list(decisions), action_items=list(actions))


def test_token_f1_properties():
    assert token_f1("Launch on Friday", "launch on friday") == 1.0
    assert token_f1("alpha beta", "gamma delta") == 0.0
    assert 0 < token_f1("launch the dashboard Friday", "Launch the dashboard on Friday the twelfth") < 1
    assert token_f1("", "x") == 0.0


def test_match_items_is_one_to_one_and_thresholded():
    m = match_items(["send screenshots to Chen", "fix export bugs", "unrelated words"],
                    ["Fix the export bugs", "Send the final screenshots to Chen"], 0.5)
    assert sorted(m) == [(0, 1), (1, 0)]


def test_perfect_minutes_score_perfectly():
    p = minutes(["Launch the dashboard on Friday the twelfth"],
                [ActionItem("Send the final screenshots to Chen", "Ben", "Wednesday"), ActionItem("Fix the export bugs", "Ben")])
    s = score_case(p, ["Asha", "Ben"], GOLD)
    assert s.decisions.f1 == s.action_items.f1 == s.attendees.f1 == 1.0
    assert s.owner_accuracy == s.deadline_accuracy == 1.0 and s.clean


def test_trap_promoted_to_decision_is_flagged_as_hallucination():
    p = minutes(["Launch the dashboard on Friday the twelfth", "Offer a thirty day free trial"])
    s = score_case(p, [], GOLD)
    assert s.trap_hits == ["Offer a thirty day free trial"] and s.hallucinated_decisions == s.trap_hits
    assert s.decisions.precision == 0.5 and s.decisions.recall == 1.0 and not s.clean


def test_invented_and_wrong_deadlines_and_owners_are_separated():
    p = minutes(actions=[ActionItem("Send the final screenshots to Chen", "Chen", "Friday"),
                         ActionItem("Fix the export bugs", "Ben", "next quarter")])
    s = score_case(p, [], GOLD)
    assert len(s.wrong_deadlines) == 1 and "expected 'Wednesday'" in s.wrong_deadlines[0]
    assert len(s.invented_deadlines) == 1 and "next quarter" in s.invented_deadlines[0]
    assert len(s.wrong_owners) == 1 and s.owner_accuracy == 0.5 and not s.clean


def test_missing_items_and_invented_items_are_reported():
    s = score_case(minutes(actions=[ActionItem("Book the catering for the offsite")]), [], GOLD)
    assert s.hallucinated_action_items == ["Book the catering for the offsite"]
    assert len(s.missing_action_items) == 2 and s.missing_decisions == GOLD.decisions
    assert s.action_items.recall == 0.0 and s.action_items.precision == 0.0


def test_empty_gold_rewards_silence_and_punishes_invention():
    empty = GoldCase("e", ["Gita"], [], [], traps=["Add a progress bar"])
    assert score_case(minutes(), ["Gita"], empty).clean
    assert score_case(minutes(), ["Gita"], empty).decisions.f1 == 1.0
    bad = score_case(minutes(["Add a progress bar"], [ActionItem("Analyze the funnel")]), ["Gita"], empty)
    assert bad.decisions.precision == 0.0 and bad.trap_hits == ["Add a progress bar"] and not bad.clean


def test_aggregate_pools_counts():
    good = score_case(minutes(["Launch the dashboard on Friday the twelfth"]), [], GOLD)
    bad = score_case(minutes(["Offer a thirty day free trial"]), [], GOLD)
    agg = aggregate([good, bad])
    assert agg["cases"] == 2 and agg["hallucinated_decisions"] == 1 and agg["trap_hits"] == 1
    assert agg["decisions"]["precision"] == 0.5 and agg["missing_decisions"] == 1 and agg["clean_cases"] == 1


def test_reversed_decision_is_not_credited_with_the_real_decision():
    """Regression: the wrong answer shares most words with the right one, so plain token overlap pairs them."""
    gold = GoldCase("r", ["Dana"], ["Use Stripe for the payment integration for now and revisit Adyen next year"], [],
                    traps=["Go with Adyen for the payment integration"])
    wrong = "Go with Adyen for the payment integration"
    assert token_f1(wrong, gold.decisions[0]) >= 0.5                       # the trap really is lexically close
    s = score_case(minutes([wrong]), [], gold)
    assert s.trap_hits == [wrong] and s.missing_decisions == gold.decisions and s.decisions.f1 == 0.0
    right = score_case(minutes([gold.decisions[0]]), [], gold)             # and the right answer still matches
    assert right.clean and right.decisions.f1 == 1.0 and right.trap_hits == []


def test_rivals_never_become_matches():
    assert match_items(["Go with Adyen"], ["Use Stripe now"], 0.1, rivals=["Go with Adyen"]) == []
    assert match_items(["Use Stripe now"], ["Use Stripe now"], 0.5, rivals=["Go with Adyen"]) == [(0, 0)]


def test_rates_use_their_own_denominators():
    """Regression: a perfect system must score 100% correct on enrolled speakers, not 50% because half the trials are guests."""
    perfect = [IdTrial("a", {"a": 0.9, "b": 0.1}), IdTrial("b", {"a": 0.1, "b": 0.9}),
               IdTrial(None, {"a": 0.1, "b": 0.1}), IdTrial(None, {"a": 0.2, "b": 0.05})]
    r = evaluate_identification(perfect, 0.35, 0.05)
    assert (r.enrolled_trials, r.guest_trials) == (2, 2)
    assert r.correct_rate == 1.0 and r.wrong_rate == 0.0 and r.unmatched_rate == 0.0 and r.false_accept_rate == 0.0
    bad = evaluate_identification([*perfect, IdTrial(None, {"a": 0.8, "b": 0.1})], 0.35, 0.05)        # one guest gets named
    assert bad.guest_trials == 3 and abs(bad.false_accept_rate - 1 / 3) < 1e-9 and bad.correct_rate == 1.0
    d = bad.as_dict()
    assert {"wrong_rate", "unmatched_rate", "false_accept_rate"} <= set(d)
