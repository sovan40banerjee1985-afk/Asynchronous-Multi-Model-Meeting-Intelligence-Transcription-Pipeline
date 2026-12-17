import pytest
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
    # Paul never appears in the transcript, so the note names him and says which section lost the claim.
    assert any(n.startswith("Discussion point claim removed") and "Paul" in n for n in rep.notes)


def test_unsupported_summary_sentence_is_removed_but_supported_sentence_remains():
    m = Minutes(
        "The team plans the dashboard release. The company will hire ten engineers in Berlin.",
    )
    out, rep = check(m, TRANSCRIPT, ["Asha", "Ben"])
    assert "dashboard release" in out.summary
    assert "hire ten engineers" not in out.summary
    assert any(note.startswith("Summary claim removed") for note in rep.notes)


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
    assert any(note.startswith("Summary claim removed") for note in rep.notes)


def test_summary_survivor_does_not_dangle_after_removals():
    transcript = "The marketing materials are ready. Customer support plan for launch day inquiries."
    m = Minutes(
        "Paul is fixing a database outage nobody mentioned. "
        "The discussion then shifted to the customer support plan for launch day inquiries."
    )
    out, _ = check(m, transcript, [])
    assert not out.summary.lower().startswith("the discussion then")
    assert out.summary.startswith("The meeting covered the customer support plan")


# ---------------------------------------------------------------------------------------------------------------
# Evidence-based validation: the "SD" meeting from the bug report and the failure modes around it.
# ---------------------------------------------------------------------------------------------------------------
from app.domain.faithfulness import (  # noqa: E402
    CONTRADICTED,
    DIRECT,
    PARAPHRASE,
    REPEATS_REJECTED,
    UNSUPPORTED,
    split_claims,
)

LABELS = ["SPEAKER_00", "SPEAKER_01"]
SD = """
[00:00-00:12] SPEAKER_00: Quick status check on the launch. The marketing push is ready and all the promotional materials are done.
[00:12-00:25] SPEAKER_01: Good. What about customer support? We need a plan for handling user inquiries on launch day.
[00:25-00:40] SPEAKER_00: Support is still being staffed. One issue is not fixed yet. Do we have a backup plan or a timeline for resolving it?
[00:40-00:48] SPEAKER_01: I don't know yet. Let's revisit this tomorrow.
"""
MARKETING = ("During the meeting the team confirmed that the marketing materials for the upcoming launch "
             "are fully prepared.")


def _by_claim(rep, fragment):
    return next(f for f in rep.findings if fragment in f.claim)


def test_paul_involvement_is_rejected_everywhere_and_named_in_the_warning():
    m = Minutes(
        "A team member named Paul is addressing the issue.",
        discussion_points=["Paul's involvement in fixing an unresolved issue", "Customer support readiness"],
    )
    out, rep = check(m, SD, LABELS)
    assert out.discussion_points == ["Customer support readiness"]
    # Every summary sentence was rejected, so the summary is rebuilt from the independently verified point only.
    assert out.summary == "Discussion covered: Customer support readiness."
    assert "Paul" not in out.summary
    assert any(n.startswith("Discussion point claim removed") and "Paul" in n for n in rep.notes)
    assert any(n.startswith("Summary claim removed") and "Paul" in n for n in rep.notes)
    assert _by_claim(rep, "named Paul").status == UNSUPPORTED


def test_supported_marketing_paraphrase_is_retained():
    out, rep = check(Minutes(MARKETING), SD, LABELS)
    assert out.summary == MARKETING
    f = _by_claim(rep, "marketing materials")
    assert f.status in (PARAPHRASE, DIRECT) and not f.removed and f.support >= 0.5
    assert "promotional materials are done" in f.evidence       # the evidence it relied on is recorded
    assert rep.notes == []


def test_unsupported_backup_plan_commitment_is_rejected_but_the_question_is_kept():
    m = Minutes(
        "The speaker asked whether there is a backup plan or timeline for resolving the issue.",
        decisions=["The team agreed on a backup plan with a timeline for resolving the issue"],
    )
    out, rep = check(m, SD, LABELS)
    assert out.decisions == []
    note = next(n for n in rep.notes if n.startswith("Decision claim removed"))
    assert "agreement or commitment" in note and "question" in note
    assert "speaker asked whether" in out.summary               # the legitimate question survives


def test_legitimate_customer_support_discussion_is_retained_next_to_paul():
    m = Minutes(
        "The marketing materials are fully prepared. "
        "The discussion then shifted to the customer support plan for handling user inquiries on launch day. "
        "Paul is fixing the outstanding issue."
    )
    out, rep = check(m, SD, LABELS)
    assert "customer support plan" in out.summary and "marketing materials" in out.summary
    assert "Paul" not in out.summary
    assert [n for n in rep.notes if n.startswith("Summary claim removed")] and len(rep.notes) == 1


def test_rejected_claim_cannot_reappear_in_summary_in_other_words():
    rejected = "The outstanding billing issue is being handled by the finance team"
    reworded = "The outstanding issue is being handled."
    # Alone, the reworded sentence is lexically "supported" (issue + handled~fixed)...
    _, alone = check(Minutes(reworded), SD, LABELS)
    assert alone.notes == []
    # ...but not once the specific claim it restates has been rejected from another section.
    out, rep = check(Minutes(reworded, discussion_points=[rejected]), SD, LABELS)
    assert out.discussion_points == []
    f = _by_claim(rep, "outstanding issue is being handled")
    assert f.status == REPEATS_REJECTED and f.removed
    assert "restates a claim already rejected" in f.reason
    # An unrelated, genuinely supported statement about the same topic is NOT collateral damage.
    out2, _ = check(Minutes("One issue was not fixed yet.", discussion_points=[rejected]), SD, LABELS)
    assert out2.summary == "One issue was not fixed yet."


def test_one_unsupported_claim_does_not_remove_unrelated_supported_claims():
    m = Minutes("The marketing materials are ready; the new pricing model was approved by Priya.")
    out, rep = check(m, SD, LABELS)
    assert out.summary == "The marketing materials are ready."
    assert len([n for n in rep.notes if n.startswith("Summary claim removed")]) == 1
    assert "Priya" in rep.notes[0]


def test_unsupported_clause_removed_from_a_longer_sentence():
    m = Minutes("The marketing push is ready, but a team member named Paul is addressing the open issue.")
    out, _ = check(m, SD, LABELS)
    assert out.summary == "The marketing push is ready."


def test_contradictory_claims_are_rejected():
    out, rep = check(Minutes("The marketing materials are not ready."), SD, LABELS)
    assert rep.findings[0].status == CONTRADICTED and out.summary.startswith("No sufficiently")
    assert "opposite" in rep.notes[0]
    out, rep = check(Minutes("The marketing push is delayed."), SD, LABELS)      # antonym of "ready"
    assert rep.findings[0].status == CONTRADICTED
    # negation that agrees with the transcript is fine
    out, rep = check(Minutes("One issue is not fixed yet."), SD, LABELS)
    assert rep.notes == [] and out.summary == "One issue is not fixed yet."


def test_hallucinated_names_numbers_decisions_and_owners_are_rejected():
    m = Minutes(
        "Priya approved a 40000 dollar budget.",
        discussion_points=["Marketing materials are ready", "Hiring plan for the Berlin office"],
        decisions=["Hire two engineers", "Launch is ready"],
        action_items=[ActionItem("Fix the issue", "Priya", "next quarter")],
    )
    out, rep = check(m, SD, LABELS)
    assert out.discussion_points == ["Marketing materials are ready"]
    assert out.decisions == ["Launch is ready"]
    assert out.summary == "Decisions: Launch is ready. Discussion covered: Marketing materials are ready."
    assert "Priya" not in out.summary and "40000" not in out.summary
    assert out.action_items[0].owner == "Not stated" and out.action_items[0].deadline == "Not stated"
    joined = " ".join(rep.notes)
    assert "40000" in joined and "Priya" in joined and "Berlin" in joined and "2" in joined


def test_placeholder_values_are_rejected_not_published():
    m = Minutes("None", discussion_points=["None", "N/A", "Customer support readiness"],
                decisions=["null", "TBD"], action_items=[ActionItem("None", "None", "null")])
    out, rep = check(m, SD, LABELS)
    assert out.discussion_points == ["Customer support readiness"]
    assert out.decisions == [] and out.action_items == []
    assert out.summary.startswith("No sufficiently")
    assert any("placeholder" in n for n in rep.notes)
    assert all(f.status != DIRECT for f in rep.findings if f.claim in {"None", "N/A", "null", "TBD"})


def test_low_overlap_paraphrases_are_retained():
    tr = "[00:00-00:10] SPEAKER_00: All the promo collateral is complete. The bug is still open, nobody has patched it."
    m = Minutes("The promotional assets are finished.", discussion_points=["Marketing assets ready"])
    out, rep = check(m, tr, LABELS)
    assert out.summary == "The promotional assets are finished." and out.discussion_points == ["Marketing assets ready"]
    assert rep.findings[0].status == PARAPHRASE
    # and a same-vocabulary claim about something else is still rejected: synonyms are not a lower bar
    out, rep = check(Minutes("The promotional assets need legal review by the finance department."), tr, LABELS)
    assert out.summary.startswith("No sufficiently")


def test_absence_claims_checked_against_what_was_actually_said():
    ok = "The speaker raised a question about a backup plan, but no concrete plan or decision was stated."
    out, rep = check(Minutes(ok), SD, LABELS)
    assert out.summary == ok and rep.notes == []
    agreed = SD + "[00:48-00:55] SPEAKER_00: Yes, we agreed on a backup plan, I'll write it up.\n"
    out, rep = check(Minutes("No plan was decided for the backup."), agreed, LABELS)
    assert rep.findings[0].status == CONTRADICTED


def test_notes_name_the_section_and_never_claim_summary_text_was_removed_from_published_minutes():
    m = Minutes("Priya approved the budget.", discussion_points=["Hiring plan for Berlin"],
                decisions=["Open a Berlin office"], action_items=[ActionItem("Hire engineers in Berlin", "Ben")])
    _, rep = check(m, SD, LABELS)
    sections = {n.split(" claim removed")[0] for n in rep.notes}
    assert sections == {"Summary", "Discussion point", "Decision", "Action item"}
    assert not any("published minutes" in n for n in rep.notes)
    f = rep.findings[0]
    assert f.section in {"discussion", "decision", "action", "summary"} and f.reason and f.removed


def test_split_claims_only_splits_where_both_sides_stand_alone():
    assert split_claims("The materials are ready; support is being staffed.") == [
        "The materials are ready", "support is being staffed"]
    assert split_claims("It was raised, but nothing was said.") == ["It was raised, but nothing was said"]
    assert split_claims("The team reviewed the budget and the timeline.") == [
        "The team reviewed the budget and the timeline"]
    assert len(split_claims("The marketing push is ready and the support plan is being staffed.")) == 2


def test_optional_independent_judge_can_rescue_or_veto_but_never_override_hard_rules():
    scattered = "The promo launch kit was shipped to legal."
    out, _ = check(Minutes(scattered), SD, LABELS)
    assert out.summary.startswith("No sufficiently")                      # weak without a judge
    # Its words are spread over unrelated sentences, so no single transcript sentence is its evidence: even a judge
    # that says "entails" to everything cannot lift it (the judge advises; it never invents evidence).
    out, rep = check(Minutes(scattered), SD, LABELS, judge=lambda c, e: "entails")
    assert out.summary.startswith("No sufficiently") and "not accepted" in rep.findings[0].reason
    # A genuine borderline paraphrase, with one sentence behind it, is lifted by the judge.
    tr = "[00:00-00:10] SPEAKER_00: Paul is sorting out the open problem with the checkout page this week."
    borderline = "Paul's involvement in resolving an outstanding issue"
    out, _ = check(Minutes(borderline), tr, LABELS)
    assert out.summary.startswith("No sufficiently")
    out, rep = check(Minutes(borderline), tr, LABELS, judge=lambda c, e: "entails")
    assert out.summary == borderline and rep.findings[0].status == PARAPHRASE
    out, rep = check(Minutes(MARKETING), SD, LABELS, judge=lambda c, e: "contradicts")
    assert rep.findings[0].status == CONTRADICTED
    out, rep = check(Minutes("Paul fixed it."), SD, LABELS, judge=lambda c, e: "entails")
    assert out.summary.startswith("No sufficiently")                      # an unseen name is not rescuable
    out, _ = check(Minutes(MARKETING), SD, LABELS, judge=lambda c, e: 1 / 0)
    assert out.summary == MARKETING                                       # a crashing judge is ignored


# ---------------------------------------------------------------------------------------------------------------
# Regression: the exact marketing-readiness sentence that the old lexical check removed at 43% support.
# The original SD recording's transcript is not in the repository, so this runs against (a) the repository's own
# marketing/Paul transcript from test_weak_paul_issue_discussion_point_is_removed and (b) the SD reconstruction above.
# ---------------------------------------------------------------------------------------------------------------
REPO_MARKETING_TRANSCRIPT = "The marketing materials are ready. Customer support resources are being assembled."


def test_exact_marketing_sentence_survives_and_paul_is_rejected_on_the_repository_transcript():
    paul_summary = "It was mentioned that a specific issue had not yet been fixed, but a team member named Paul is addressing it."
    m = Minutes(
        MARKETING + " " + paul_summary,
        discussion_points=["Paul's involvement in fixing an unresolved issue", "Marketing materials are ready"],
    )
    out, rep = check(m, REPO_MARKETING_TRANSCRIPT, [])
    marketing = _by_claim(rep, "marketing materials for the upcoming launch")
    assert not marketing.removed and marketing.status == PARAPHRASE and marketing.support > 0.5
    assert MARKETING in out.summary
    assert "Paul" not in out.summary and out.discussion_points == ["Marketing materials are ready"]
    assert _by_claim(rep, "named Paul").removed and "Paul" in _by_claim(rep, "named Paul").reason
    assert not any("published minutes" in n for n in rep.notes)


def test_exact_marketing_sentence_survives_and_paul_is_rejected_on_the_sd_transcript():
    paul = "a team member named Paul is addressing it"
    m = Minutes(f"{MARKETING} It was mentioned that a specific issue had not yet been fixed, but {paul}.")
    out, rep = check(m, SD, LABELS)
    assert MARKETING in out.summary and "Paul" not in out.summary
    assert "had not yet been fixed" in out.summary          # the supported half of the Paul sentence is kept
    assert _by_claim(rep, "marketing materials").status in (PARAPHRASE, DIRECT)
    assert _by_claim(rep, "named Paul").removed


def test_paraphrase_is_not_a_lower_bar_the_same_sentence_with_an_invented_fact_is_removed():
    invented = MARKETING.replace("are fully prepared", "were approved by the board in Berlin")
    out, rep = check(Minutes(invented), REPO_MARKETING_TRANSCRIPT, [])
    assert out.summary.startswith("No sufficiently") and rep.findings[0].removed


# ---------------------------------------------------------------------------------------------------------------
# Cross-section consistency: the production scenario. Summary kept the marketing sentence and dropped Paul, but the
# Discussion Points still published "Paul's involvement ..." (curly apostrophe) because (a) the name check did not
# recognise "Paul\u2019s" and (b) claims rejected from the Summary were never applied to the other sections.
# ---------------------------------------------------------------------------------------------------------------
PROD_SUMMARY = "Marketing materials are ready and production launch is expected to be seamless."
PAUL_SUMMARY = "A team member named Paul is addressing the support issue."
BACKUP_TOPIC = "Backup plan and timeline for issue resolution."
SUPPORT_TOPIC = "Customer support readiness for launch day"


def _published(out):
    return [out.summary, *out.discussion_points, *out.decisions, *(a.action for a in out.action_items)]


def _assert_warnings_match_removals(out, rep):
    """Every removed claim is reported exactly once, in its own section; nothing reported is still published."""
    label = {"summary": "Summary", "discussion": "Discussion point", "decision": "Decision", "action": "Action item"}
    removed = [f for f in rep.findings if f.removed]
    claim_notes = [n for n in rep.notes if " claim removed" in n or " removed (placeholder)" in n]
    assert len(claim_notes) == len(removed)
    for f in removed:
        shown = f.claim if len(f.claim) <= 200 else f.claim[:199]
        matching = [n for n in claim_notes if n.startswith(label[f.section]) and f'"{shown}' in n]
        assert len(matching) == 1, f"{f.section}: {f.claim!r}"
        assert f.reason and not any(f.claim in text for text in _published(out))


@pytest.mark.parametrize("apos", ["\u2019", "'"], ids=["curly", "straight"])
def test_production_scenario_paul_is_removed_from_every_section(apos):
    m = Minutes(
        f"{PROD_SUMMARY} {PAUL_SUMMARY}",
        discussion_points=[f"Paul{apos}s involvement in addressing a support issue.", BACKUP_TOPIC, SUPPORT_TOPIC],
        decisions=["Paul will address the support issue"],
        action_items=[ActionItem("Paul to address the support issue", "Paul", "Not stated")],
    )
    out, rep = check(m, SD, LABELS)
    assert out.summary == PROD_SUMMARY
    assert out.discussion_points == [BACKUP_TOPIC, SUPPORT_TOPIC]       # broader topics preserved
    assert out.decisions == [] and out.action_items == []
    assert not any("Paul" in text for text in _published(out))
    _assert_warnings_match_removals(out, rep)
    sections = [f.section for f in rep.findings if f.removed]
    assert sorted(sections) == ["action", "decision", "discussion", "summary"]


def test_claim_rejected_from_the_summary_is_removed_from_the_other_sections_too():
    rejected = "The outstanding billing issue is being handled by the finance team."
    m = Minutes(
        f"{PROD_SUMMARY} {rejected}",
        discussion_points=["Outstanding issue being handled", SUPPORT_TOPIC, "One issue not fixed yet"],
        decisions=["Handle the outstanding issue"],
        action_items=[ActionItem("Handle the outstanding issue", "Not stated", "Not stated")],
    )
    # each restatement is acceptable on its own, so without cross-section reconciliation they all publish
    alone, _ = check(Minutes("x", discussion_points=m.discussion_points, decisions=m.decisions,
                             action_items=m.action_items), SD, LABELS)
    assert "Outstanding issue being handled" in alone.discussion_points and alone.decisions and alone.action_items
    out, rep = check(m, SD, LABELS)
    assert out.summary == PROD_SUMMARY
    assert out.discussion_points == [SUPPORT_TOPIC, "One issue not fixed yet"]   # unrelated/broader topics survive
    assert out.decisions == [] and out.action_items == []
    removed = {f.section: f for f in rep.findings if f.removed and f.status == REPEATS_REJECTED}
    assert set(removed) == {"discussion", "decision", "action"}
    assert "restates a claim already rejected from the Summary list" in removed["discussion"].reason
    _assert_warnings_match_removals(out, rep)


def test_order_of_sections_does_not_decide_what_is_published():
    # the unsupported claim sits in the Discussion Points; its reworded twin is the (otherwise acceptable) Summary
    rejected = "The outstanding billing issue is being handled by the finance team"
    a, _ = check(Minutes("The outstanding issue is being handled.", discussion_points=[rejected]), SD, LABELS)
    b, _ = check(Minutes(f"{rejected}.", discussion_points=["The outstanding issue is being handled"]), SD, LABELS)
    assert a.summary.startswith("No sufficiently") and a.discussion_points == []
    assert b.summary.startswith("No sufficiently") and b.discussion_points == []


def test_specific_unsupported_claims_go_but_the_broader_topics_stay():
    m = Minutes(
        "Customer support readiness for launch day was discussed. "
        "The team agreed on a backup plan with a committed timeline for resolving the issue.",
        discussion_points=[SUPPORT_TOPIC, BACKUP_TOPIC, "Backup plan and timeline established for issue resolution"],
        decisions=["Team agreed on a backup plan and timeline"],
    )
    out, rep = check(m, SD, LABELS)
    assert out.summary == "Customer support readiness for launch day was discussed."
    assert out.discussion_points == [SUPPORT_TOPIC, BACKUP_TOPIC]       # the topic stays, the commitment goes
    assert out.decisions == []
    assert any("agreement or commitment" in n and n.startswith("Decision claim removed") for n in rep.notes)
    assert any("agreement or commitment" in n and n.startswith("Discussion point claim removed") for n in rep.notes)
    _assert_warnings_match_removals(out, rep)


def test_backup_plan_topic_is_dropped_only_when_the_transcript_never_discusses_it():
    no_backup = "[00:00-00:10] SPEAKER_00: The marketing push is ready. Customer support is staffed for launch day."
    out, rep = check(Minutes(PROD_SUMMARY, discussion_points=[BACKUP_TOPIC, SUPPORT_TOPIC]), no_backup, LABELS)
    assert out.discussion_points == [SUPPORT_TOPIC]
    assert any("backup" in n.lower() and n.startswith("Discussion point claim removed") for n in rep.notes)


def test_curly_apostrophe_possessive_names_are_recognised_everywhere():
    for text in ("Paul\u2019s involvement in addressing a support issue", "Paul's involvement in addressing a support issue"):
        _, rep = check(Minutes("x", discussion_points=[text]), SD, LABELS)
        f = rep.findings[0]
        assert f.removed and "Paul" in f.reason and "never appears in the transcript" in f.reason
    # a name that IS in the transcript (a speaker) is not rejected just for being a name
    tr = SD.replace("SPEAKER_00", "Asha")
    out, _ = check(Minutes("x", discussion_points=["Asha\u2019s question about the backup plan"]), tr, ["Asha", "SPEAKER_01"])
    assert out.discussion_points == ["Asha\u2019s question about the backup plan"]