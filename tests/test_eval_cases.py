"""The shipped gold cases: self-consistency, and the faithfulness checker's behaviour on realistic transcripts."""
import json
from pathlib import Path

from app.domain.evaluation import GoldCase, aggregate, score_case
from app.domain.faithfulness import check
from app.domain.minutes import ActionItem, Minutes

CASES = Path(__file__).resolve().parent.parent / "eval" / "cases"


def load():
    out = []
    for f in sorted(CASES.glob("*.json")):
        d = json.loads(f.read_text())
        out.append((GoldCase.from_dict(d), (CASES / d["transcript"]).read_text()))
    return out


def as_minutes(g: GoldCase) -> Minutes:
    # copy every list: tests append to the result and must never mutate the gold case
    return Minutes("", list(g.discussion_points), list(g.decisions),
                   [ActionItem(a.action, a.owner, a.deadline) for a in g.action_items])


def test_there_are_cases_covering_each_failure_mode():
    cases = load()
    assert len(cases) >= 3
    assert any(g.traps and g.decisions for g, _ in cases)                    # proposal vs decision
    assert any(not g.decisions and not g.action_items for g, _ in cases)     # nothing decided
    assert all(g.attendees for g, _ in cases)


def test_gold_attendees_actually_speak_in_the_transcript():
    for g, text in load():
        for name in g.attendees:
            assert f"] {name}:" in text, (g.id, name)


def test_gold_scores_perfectly_against_itself_and_aggregates_clean():
    scores = [score_case(as_minutes(g), g.attendees, g) for g, _ in load()]
    assert all(s.clean and s.decisions.f1 == 1.0 and s.action_items.f1 == 1.0 for s in scores)
    agg = aggregate(scores)
    assert agg["hallucinated_decisions"] == 0 and agg["clean_cases"] == len(scores)


def test_faithfulness_checker_does_not_flag_correct_minutes():
    """No false alarms: a checker that cries wolf on correct minutes would be ignored by users."""
    for g, text in load():
        _, report = check(as_minutes(g), text, g.attendees)
        assert report.notes == [], (g.id, report.notes)
        assert report.score >= 0.7, (g.id, report.score)


def test_faithfulness_checker_catches_injected_hallucinations_on_real_text():
    cases = {g.id: (g, text) for g, text in load()}
    g, text = cases["01_product_launch"]
    bad = as_minutes(g)
    bad.decisions.append("Increase the marketing budget to 50000 dollars")           # invented number
    bad.action_items.append(ActionItem("Send the screenshots", "Priya", "next quarter"))    # real task, invented owner + deadline
    bad.action_items.append(ActionItem("Prepare the press kit", "Ben", "Friday"))           # invented task: removed outright
    fixed, report = check(bad, text, g.attendees)
    joined = " ".join(report.notes)
    assert "50000" in joined and "Priya" in joined and "next quarter" in joined
    assert "Prepare the press kit" in joined and all(a.action != "Prepare the press kit" for a in fixed.action_items)
    sent = next(a for a in fixed.action_items if a.action == "Send the screenshots")
    assert sent.owner == "Not stated" and sent.deadline == "Not stated"

    g3, t3 = cases["03_nothing_decided"]
    invented = Minutes("s", decisions=["Add a progress bar to the onboarding flow"],
                       action_items=[ActionItem("Hugo to analyze the funnel numbers by Friday", "Hugo", "Friday")])
    _, rep = check(invented, t3, g3.attendees)
    assert any("Friday" in n for n in rep.notes)               # the deadline was never said


def test_scorer_and_checker_are_complementary():
    """The faithfulness check is lexical: it cannot see that a 'decision' was only a proposal. The gold-based scorer can.
    This is why both exist (and why the README calls the checker a heuristic)."""
    g, text = next((g, t) for g, t in load() if g.id == "01_product_launch")
    promoted = as_minutes(g)
    promoted.decisions.append("Offer a thirty day free trial")                      # said in the meeting, but NOT decided
    _, report = check(promoted, text, g.attendees)
    assert report.notes == []                                                       # grounded in the text: checker passes it
    assert score_case(promoted, g.attendees, g).trap_hits == ["Offer a thirty day free trial"]   # the scorer catches it
