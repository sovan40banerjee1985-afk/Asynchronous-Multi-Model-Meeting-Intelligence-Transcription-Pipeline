"""Structured minutes: schema, validation of LLM output, prompts, markdown rendering."""
from __future__ import annotations

# it is responsible for creating the meeting-minutes structure, validating AI-generated output, building prompts for the LLM and rendering the final minutes as Markdown

"""Structured minutes: schema, validation of LLM output, prompts, markdown rendering."""

import json
import re
from collections.abc import (Mapping, 
                              Sequence)
from dataclasses import (asdict, # Convert dataclass objects into dictionaries
                          dataclass, 
                          field) # configure dataclass fields
from typing import Any

from app.domain.errors import MinutesValidationError # Custom exception for invalid minutes


# Default values and validation limits used throughout this module.

# Default value when an owner or deadline is missing
NOT_STATED = "Not stated"

# Maximum number of items allowed in a list
MAX_ITEMS = 50

# Maximum number of characters allowed in a text field
MAX_TEXT = 1500

# Common model-generated placeholders that mean no owner/deadline was stated.
# Normalize these at the schema boundary so literal "None"/"null" never leak
# into the user-facing minutes.
_UNSTATED_VALUES = frozenset({
    "", "none", "null", "nil", "unknown", "n/a", "na",
    "not specified", "not provided", "unspecified", "tbd", "to be determined",
})


def _optional_fact(value: Any, what: str) -> str:
    """Validate an optional owner/deadline and canonicalize empty placeholders."""
    if value is None:
        return NOT_STATED
    text = _text(value, what)
    if text.casefold() in _UNSTATED_VALUES:
        return NOT_STATED
    return text


# Represents one task identified in the meeting.
# this class represents one task discussed during a meeting
@dataclass
class ActionItem:
    action: str                         # What needs to be done.
    owner: str = NOT_STATED             # Who is responsible.
    deadline: str = NOT_STATED          # When it should be completed.


# Represents the complete structured meeting minutes.
# this is the main data structure for our MOM
@dataclass
class Minutes:
    # overall meeting summary
    summary: str
    # Topic discussed
    discussion_points: list[str] = field(default_factory=list)
    # Decision made
    decisions: list[str] = field(default_factory=list)
    # Tasks , owner and deadlines
    action_items: list[ActionItem] = field(default_factory=list)
    # Warning from automatic transcript checks
    verification_notes: list[str] = field(default_factory=list)


    # this one create a dict of our object
    # Convert this Minutes object and its nested ActionItem objects into dictionaries.
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


    # this one converts dict to object
    # Create a Minutes object from an existing dictionary.
    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Minutes:
        return cls(
            summary=d.get("summary", ""),
            discussion_points=list(d.get("discussion_points", [])),
            decisions=list(d.get("decisions", [])),
            action_items=[ActionItem(**a) for a in d.get("action_items", [])],
            verification_notes=list(d.get("verification_notes", [])),
        )


# ----------------------------------------------------------------
# VALIDATION


# its job is to check whether the AI's output contains acceptable values
# Validate and clean one text value.
# Problem it solves: A field from the AI might contain an invalid value or excessive text
def _text(v: Any,what: str) -> str:

    # Reject values that should not be accepted as text.
    if isinstance(v, bool) or v is None or isinstance(v, (dict, list)):
        raise MinutesValidationError(f"{what} must be a string")

    # Convert the value to a string and remove surrounding whitespace.
    s = str(v).strip()

    # Reject text exceeding the configured character limit.
    if len(s) > MAX_TEXT:
        raise MinutesValidationError(
            f"{what} is longer than {MAX_TEXT} characters"
        )

    return s


# Problem it solves: Ai might return discussion points or decisions in the wrong format
# Validate a list containing text values.
def _str_list(v: Any, *, what: str) -> list[str]:

    # Missing list data is treated as an empty list.
    if v is None:
        return []

    # Reject values that are not Python lists.
    if not isinstance(v, list):
        raise MinutesValidationError(f"{what} must be a list")

    # Limit the number of elements.
    if len(v) > MAX_ITEMS:
        raise MinutesValidationError(
            f"{what} has more than {MAX_ITEMS} items"
        )

    # Validate every element with _text() and remove empty strings.
    return [s for s in (_text(x, f"{what}[]") for x in v) if s]


# Extract a JSON object from the LLM's response.
# this is helper function
# Problem it solves: The LLM sometimes returns JSON surrounded by extratext or Makrdown code fences
def extract_json_object(raw: str) -> str:

    # Remove whitespace from the beginning and end.
    raw = raw.strip()

    # Look for JSON inside Markdown code fences.
    fenced = re.search(
        r"```(?:json)?\s*(.*?)```",
        raw,
        re.S | re.I
    )

    # If a code fence exists, keep only its contents.
    if fenced:
        raw = fenced.group(1).strip()

    # Find the first opening brace and the last closing brace.
    first, last = raw.find("{"), raw.rfind("}")

    # Reject the response if no JSON object can be found.
    if first == -1 or last <= first:
        raise MinutesValidationError("no JSON object found in the output")

    # Return the text containing the JSON object.
    return raw[first:last + 1]


# This is the function that brings the valiidation helpers together
# Parse the LLM response, validate its fields and return a Minutes object.
def parse_minutes_json(raw: str) -> Minutes:

    try:
        # Extract JSON and convert the JSON string into a Python object.
        data = json.loads(extract_json_object(raw))

    # Convert invalid JSON syntax into the application's custom error.
    except json.JSONDecodeError as e:
        raise MinutesValidationError(
            f"invalid JSON: {e.msg} at position {e.pos}"
        ) from e

    # The top-level JSON value must be a dictionary.
    if not isinstance(data, dict):
        raise MinutesValidationError(
            "top-level value must be a JSON object"
        )

    # Extract and validate the meeting summary.
    summary = _text(data.get("summary"), "summary")

    # A meeting summary cannot be empty.
    if not summary:
        raise MinutesValidationError("summary must not be empty")

    # Get the action items; use an empty list if the value is missing or falsy.
    items_raw = data.get("action_items") or []

    # Action items must be a list containing no more than 50 entries.
    if not isinstance(items_raw, list) or len(items_raw) > MAX_ITEMS:
        raise MinutesValidationError(
            "action_items must be a list (max 50)"
        )

    # This list will contain validated ActionItem objects.
    items: list[ActionItem] = []

    # Process each action item separately.
    for i, it in enumerate(items_raw):

        # Each action item must be represented by a dictionary.
        if not isinstance(it, dict):
            raise MinutesValidationError(
                f"action_items[{i}] must be an object"
            )

        # Extract and validate the action description.
        action = _text(it.get("action"), f"action_items[{i}].action")

        # Skip empty/null-like placeholders; they are not real tasks.
        if not action or action.casefold() in {
            "none", "null", "nil", "unknown", "n/a", "na",
            "not stated", "not specified", "not provided", "unspecified", "tbd",
            "to be determined",
        }:
            continue

        # Extract and validate the owner; use Not stated if missing or empty.
        owner = _optional_fact(
            it.get("owner"),
            f"action_items[{i}].owner",
        )

        # Missing or placeholder deadlines use one consistent display value.
        deadline = _optional_fact(
            it.get("deadline"),
            f"action_items[{i}].deadline",
        )

        # Create an ActionItem object and add it to the validated list.
        items.append(ActionItem(action, owner, deadline))

    # Create and return the final structured meeting minutes.
    return Minutes(
        summary=summary,
        discussion_points=_str_list(
            data.get("discussion_points"),
            what="discussion_points",
        ),
        decisions=_str_list(
            data.get("decisions"),
            what="decisions",
        ),
        action_items=items,
    )


# ----------------------------------------------------------------
# PROMPTS


# SYSTEM tells the AI how to behave
# SCHEMA_HINT tells the AI what format to produce

# 1. Only use transcript information.
# 2. Don't invent decisions or names.
# 3. Be careful with low-confidence speech.
# 4. Don't rely on overlapping speech alone.
# 5. Use "Not stated" when the owner or deadline is missing.
# System instructions that tell the LLM how to generate accurate minutes.
SYSTEM = (
    "You write evidence-grounded meeting minutes from a speaker-labeled transcript. "
    "Use only facts explicitly supported by the supplied meeting content; never invent names, "
    "numbers, dates, decisions, commitments, owners, or deadlines. "
    "A discussion, suggestion, question, or proposed task is NOT an action item unless someone "
    "clearly accepts, commits to, or is explicitly assigned that task. "
    "Do not turn statements such as 'we are working on it' into a specific person's task unless "
    "the transcript clearly identifies that person as responsible. "
    "Use only a speaker label or a person explicitly named in the transcript as an owner. "
    "If responsibility or timing is ambiguous or absent, use the exact value "
    f'"{NOT_STATED}". '
    "Do not infer that an action was agreed merely because it was discussed. "
    "Segments tagged [low confidence] may be mis-transcribed and [overlapping speech] may mix speakers: "
    "never base a decision, owner, deadline, or action item on those segments alone. "
    "When evidence is insufficient, omit the item rather than guessing. "
    "A short transcript deserves a short summary; never add detail to make it longer."
)


# Expected JSON structure that the LLM must return.
SCHEMA_HINT = (
    "Return ONLY a JSON object, no prose and no code fences, with exactly these keys:\n"
    '{"summary": "overview sized to the meeting: 1-2 sentences for a short clip, up to 6 for a long meeting",\n'
    ' "discussion_points": ["one string per topic discussed"],\n'
    ' "decisions": ["one string per decision actually made"],\n'
    ' "action_items": [{"action": "what", "owner": "speaker or person named", "deadline": "when or Not stated"}]}\n'
    "Use empty lists when there is nothing to report. "
    "Never pad the summary to reach a length: write only what the transcript states, and stop. "
    "Every summary sentence must stand alone (no sentences that begin with 'Then', 'Also', 'Additionally' or 'However') "
    "and must not name a person, number or date that is absent from the transcript. "
    "Do not describe what was NOT said (for example 'no plan was stated'). "
    "Action items must be explicit commitments or assignments, not suggestions or general discussion. "
    'Use "Not stated" for any owner or deadline not directly supported by the transcript.'
)


# this one for chunking
# Build an LLM prompt for processing one part of a long transcript.
def build_chunk_prompt(
    index: int,
    total: int,
    context_notes: str,
    context_lines: Sequence[str],
    new_lines: Sequence[str]
) -> list[dict[str, str]]:

    # Store the individual sections of the user prompt.
    parts = [
        f"This is part {index + 1} of {total} of a long meeting transcript."
    ]

    # Add notes from earlier chunks if they are available.
    if context_notes:
        parts.append(
            "Notes from earlier parts (for continuity only):\n"
            + context_notes
        )

    # Add repeated context to help the LLM understand the current chunk.
    if context_lines:
        parts.append(
            "Context repeated from the previous part "
            "(already covered, do not re-summarize):\n"
            + "\n".join(context_lines)
        )

    # Add the new transcript lines that need processing.
    parts.append("NEW transcript lines:\n" + "\n".join(new_lines))

    # Tell the LLM to produce notes only for the new transcript lines.
    parts.append(
        "Write concise bullet notes for the NEW lines only: topics, decisions made, and action items "
        "with owner and deadline when stated. Plain text bullets, no JSON."
    )

    # Return messages in the format expected by chat-based LLM APIs.
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "\n\n".join(parts)}
    ]


# Build a prompt that asks the LLM to merge notes from multiple chunks.
def build_merge_prompt(notes: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": (
                "These are notes from consecutive parts of one meeting. Merge them into one "
                "shorter set of bullet notes. Keep every decision and every action item with its owner and deadline; "
                "drop repetition.\n\n" + notes
            )
        },
    ]
# The system message contains general instructions and the user message contains the actual chunk and task



# problem its solves:
# when a meeting is dividing into chunks, the application may end up with multiple sets of notes
# Build the final prompt that asks the LLM to generate structured meeting minutes.
def build_final_prompt(
    meta: Mapping[str, str],
    speakers: Sequence[str],
    body: str,
    *,
    from_notes: bool
) -> list[dict[str, str]]:

    # Start with the meeting title, using Untitled if no title exists.
    head = [f"Meeting: {meta.get('title') or 'Untitled'}"]

    # Add the meeting date if it is available.
    if meta.get("date"):
        head.append(f"Date: {meta['date']}")

    # Add the meeting location if it is available.
    if meta.get("location"):
        head.append(f"Location: {meta['location']}")

    # Add speaker names, or unknown if there are no names.
    head.append("Speakers: " + (", ".join(speakers) or "unknown"))

    # Identify whether the LLM is receiving combined notes or a transcript.
    kind = (
        "Combined notes from all parts of the meeting"
        if from_notes
        else "Transcript"
    )

    # Combine metadata, meeting content and the required JSON schema.
    user = (
        "\n".join(head)
        + f"\n\n{kind}:\n{body}\n\n{SCHEMA_HINT}"
    )

    # Return the system and user messages.
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user}
    ]


# Problem it solves:
# -> The AI sometimes returns invalid JSON or output that fails validation
# Build a correction prompt after the LLM produces invalid output.
# This function prepares another prompt telling the AI what went wrong
def build_repair_prompt(
    previous: list[dict[str, str]],
    bad_output: str,
    error: str
) -> list[dict[str, str]]:

    return [
        # Include all previous conversation messages.
        *previous,

        # Include the rejected LLM response, limited to 4000 characters.
        {"role": "assistant", "content": bad_output[:4000]},

        # Explain the validation error and provide the expected JSON format.
        {
            "role": "user",
            "content": f"That output was rejected: {error}.\n{SCHEMA_HINT}"
        },
    ]


# ----------------------------------------------------------------
# MARKDOWN RENDERING


# Clean text before inserting it into a Markdown table cell.
def _cell(s: str) -> str:
    return (
        s.replace("|", "\\|")       # Escape pipes so they don't break table columns.
         .replace("\r", " ")        # Replace carriage returns with spaces.
         .replace("\n", " ")        # Replace newlines with spaces.
         .strip()                   # Remove surrounding whitespace.
        or NOT_STATED               # Use Not stated if the result is empty.
    )


# Convert a Minutes object into a complete Markdown meeting document.
# this is the function that creates the final meeting report
def render_markdown(
    m: Minutes,
    meta: Mapping[str, str],
    attendees: Sequence[str]
) -> str:

    # Start the document with the meeting title.
    out = [f"# {meta.get('title') or 'Meeting minutes'}"]

    # Build metadata lines for the date and location when available.
    info = [
        f"**{k}:** {meta[k]}"
        for k in ("date", "location")
        if meta.get(k)
    ]

    # Add metadata to the document if at least one value exists.
    if info:
        out.append("  \n".join(info))

    # Add the summary and attendees headings.
    out += ["## Summary", m.summary, "## Attendees"]

    # Add attendees as bullet points, or Not stated if none exist.
    out += [f"- {a}" for a in attendees] or [NOT_STATED]

    # Add discussion points as bullet points, or None recorded.
    out += ["## Discussion Points"] + (
        [f"- {p}" for p in m.discussion_points]
        or ["None recorded."]
    )

    # Add decisions as bullet points, or None recorded.
    out += ["## Decisions"] + (
        [f"- {d}" for d in m.decisions]
        or ["None recorded."]
    )

    # Add the action items section.
    out.append("## Action Items")

    # If action items exist, create a Markdown table.
    if m.action_items:
        out += [
            "| Action | Owner | Deadline |",
            "| --- | --- | --- |"
        ]

        # Create one table row for each action item.
        out += [
            f"| {_cell(a.action)} | {_cell(a.owner)} | {_cell(a.deadline)} |"
            for a in m.action_items
        ]
    else:
        # Show this message when there are no action items.
        out.append("None recorded.")

    # Include verification warnings only when they exist.
    if m.verification_notes:
        out.append("## Verification notes")

        out.append(
            "_Automatic checks against the transcript flagged these items. Review before sharing._"
        )

        # Add each verification warning as a bullet point.
        out += [f"- {n}" for n in m.verification_notes]

    # Join every section with blank lines and add a final newline.
    return "\n\n".join(out) + "\n"
