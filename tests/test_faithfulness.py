from app.domain.faithfulness import check
from app.domain.minutes import ActionItem, Minutes

TRANSCRIPT = """
[00:00-00:20] Asha: Let's ship the new dashboard on Friday. Budget is five thousand dollars, I think we agreed.
[00:20-00:40] Ben: I'll write the release notes by Thursday. Sam should review the pricing page.
"""


def test_grounded_minutes_score_high_and_unchanged():
    m = Minutes("Team plans the dashboard release.",
                decisions=["Ship the new dashboard on Friday"],
                action_items=[ActionItem("Write the release notes", "Ben", "Thursday")])
    out, rep = check(m, TRANSCRIPT, ["Asha", "Ben"])
    assert rep.score > 0.8 and rep.notes == []
    assert out.action_items[0].owner == "Ben"


def test_invented_number_flagged():
    m = Minutes("x", decisions=["Increase the budget to 90000 dollars"])
    _, rep = check(m, TRANSCRIPT, ["Asha", "Ben"])
    assert any("90000" in n for n in rep.notes)


def test_spoken_number_matches_digit():
    m = Minutes("x", decisions=["Budget set at 5 thousand dollars"])
    _, rep = check(m, TRANSCRIPT, ["Asha", "Ben"])
    assert not any("not found" in n for n in rep.notes)


def test_invented_owner_and_deadline_reset_without_mutating_input():
    m = Minutes("x", action_items=[ActionItem("Write the release notes", "Priya", "next quarter")])
    out, rep = check(m, TRANSCRIPT, ["Asha", "Ben"])
    assert out.action_items[0].owner == "Not stated" and out.action_items[0].deadline == "Not stated"
    assert m.action_items[0].owner == "Priya"          # input untouched
    assert rep.flagged == 2 and out.verification_notes == rep.notes


def test_owner_named_in_transcript_but_not_a_speaker_is_kept():
    m = Minutes("x", action_items=[ActionItem("Review the pricing page", "Sam", "Not stated")])
    out, _ = check(m, TRANSCRIPT, ["Asha", "Ben"])
    assert out.action_items[0].owner == "Sam"


def test_unsupported_claim_scores_low():
    m = Minutes("x", discussion_points=["Hiring plan for the European sales organization"])
    _, rep = check(m, TRANSCRIPT, ["Asha", "Ben"])
    assert rep.score < 0.3 and rep.flagged == 1
