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


def test_unsupported_discussion_point_is_removed_and_flagged():
    point = "Hiring plan for the European sales organization"
    m = Minutes("x", discussion_points=[point, "Release notes"])
    out, rep = check(m, TRANSCRIPT, ["Asha", "Ben"])
    assert out.discussion_points == ["Release notes"]
    assert rep.score <= 0.5 and rep.flagged == 1
    assert point in rep.notes[0]
    # The input object remains unchanged.
    assert m.discussion_points == [point, "Release notes"]


def test_discussion_point_with_invented_number_is_removed():
    m = Minutes("x", discussion_points=["Budget increased to 90000 dollars"])
    out, rep = check(m, TRANSCRIPT, ["Asha", "Ben"])
    assert out.discussion_points == []
    assert rep.flagged == 1
    assert "90000" in rep.notes[0]


def test_null_like_owner_and_deadline_are_canonicalized():
    m = Minutes(
        "x",
        action_items=[ActionItem("Write the release notes", "None", "null")],
    )
    out, _ = check(m, TRANSCRIPT, ["Asha", "Ben"])
    assert out.action_items[0].owner == "Not stated"
    assert out.action_items[0].deadline == "Not stated"
    assert m.action_items[0].owner == "None"  # input remains unchanged


def test_weak_paul_issue_discussion_point_is_removed():
    transcript = "The marketing materials are ready. Customer support resources are being assembled."
    point = "Outstanding issue being handled by Paul and its resolution timeline"
    m = Minutes("x", discussion_points=[point, "Marketing materials are ready"])
    out, rep = check(m, transcript, [])
    assert point not in out.discussion_points
    assert "Marketing materials are ready" in out.discussion_points
    assert any("33%" in note or "weakly supported" in note for note in rep.notes)


def test_unsupported_summary_sentence_is_removed_but_supported_sentence_remains():
    m = Minutes(
        "The team plans the dashboard release. The company will hire ten engineers in Berlin.",
    )
    out, rep = check(m, TRANSCRIPT, ["Asha", "Ben"])
    assert "dashboard release" in out.summary
    assert "hire ten engineers" not in out.summary
    assert any(note.startswith("Summary:") for note in rep.notes)


def test_unsupported_decisions_and_actions_are_removed():
    m = Minutes(
        "The team plans the dashboard release.",
        decisions=["Ship the new dashboard on Friday", "Open a Berlin office"],
        action_items=[
            ActionItem("Write the release notes", "Ben", "Thursday"),
            ActionItem("Hire ten engineers in Berlin", "Priya", "next quarter"),
        ],
    )
    out, _ = check(m, TRANSCRIPT, ["Asha", "Ben"])
    assert out.decisions == ["Ship the new dashboard on Friday"]
    assert [item.action for item in out.action_items] == ["Write the release notes"]


def test_placeholder_action_is_removed_during_json_parsing():
    from app.domain.minutes import parse_minutes_json

    parsed = parse_minutes_json(
        '{"summary":"Meeting held.","action_items":[{"action":"None","owner":"None"}]}'
    )
    assert parsed.action_items == []


def test_summary_with_only_unsupported_claims_gets_safe_fallback():
    m = Minutes("The company will hire ten engineers in Berlin.")
    out, rep = check(m, TRANSCRIPT, ["Asha", "Ben"])
    assert out.summary == "No sufficiently transcript-supported summary could be generated."
    assert any(note.startswith("Summary:") for note in rep.notes)
