import json

import pytest

from app.domain.errors import MinutesValidationError
from app.domain.minutes import ActionItem, Minutes, parse_minutes_json, render_markdown

GOOD = {
    "summary": "We planned the launch.",
    "discussion_points": ["Launch date", "Budget"],
    "decisions": ["Ship on Friday"],
    "action_items": [{"action": "Prepare release notes", "owner": "Asha", "deadline": "Thursday"},
                     {"action": "Book room"}],
}


def test_parses_clean_json_and_fenced_json():
    m = parse_minutes_json(json.dumps(GOOD))
    assert m.summary and m.action_items[1].owner == "Not stated"
    fenced = "Sure!\n```json\n" + json.dumps(GOOD) + "\n```\nHope this helps"
    assert parse_minutes_json(fenced).decisions == ["Ship on Friday"]


@pytest.mark.parametrize("bad, fragment", [
    ("no json here", "no JSON"),
    ('{"summary": "x",}', "invalid JSON"),
    ('{"summary": ""}', "summary"),
    ('{"summary": "x", "decisions": "a string"}', "decisions must be a list"),
    ('{"summary": "x", "action_items": [1]}', "must be an object"),
    ('{"summary": "x", "discussion_points": [{"a": 1}]}', "must be a string"),
    ("[1,2]", "no JSON object"),
])
def test_rejects_invalid(bad, fragment):
    with pytest.raises(MinutesValidationError) as e:
        parse_minutes_json(bad)
    assert fragment in str(e.value)


def test_too_many_items_rejected():
    with pytest.raises(MinutesValidationError):
        parse_minutes_json(json.dumps({"summary": "x", "decisions": ["d"] * 80}))


def test_markdown_escapes_table_cells():
    m = Minutes("s", action_items=[ActionItem("a | b\nc", "X", "Y")])
    md = render_markdown(m, {"title": "T"}, ["Asha"])
    assert "a \\| b c" in md and "# T" in md and "- Asha" in md


def test_roundtrip_dict():
    m = parse_minutes_json(json.dumps(GOOD))
    assert Minutes.from_dict(m.to_dict()) == m


@pytest.mark.parametrize("placeholder", [
    None, "", "None", "null", "unknown", "N/A", "not specified", "TBD",
])
def test_optional_owner_and_deadline_placeholders_normalize(placeholder):
    raw = json.dumps({
        "summary": "The team discussed the launch.",
        "action_items": [{
            "action": "Prepare release notes",
            "owner": placeholder,
            "deadline": placeholder,
        }],
    })
    item = parse_minutes_json(raw).action_items[0]
    assert item.owner == "Not stated"
    assert item.deadline == "Not stated"
