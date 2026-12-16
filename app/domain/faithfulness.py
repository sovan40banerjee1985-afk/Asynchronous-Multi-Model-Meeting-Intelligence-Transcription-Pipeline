"""Heuristic faithfulness check: is each claim in the minutes grounded in the transcript?

This is lexical grounding, not entailment. It catches the common small-model failures (invented numbers,
names, dates, owners) cheaply and deterministically. It does not prove a claim is *true*.
"""
from __future__ import annotations

"""Heuristic faithfulness check: is each claim in the minutes grounded in the transcript?

This is lexical grounding, not entailment. It catches common small-model failures
(invented numbers, names, dates, owners) cheaply and deterministically.
It does not prove a claim is true.
"""


# this is the faithfulness checker 

# purpose: check whether the AI-generated meeting minutes are supported by the orginal transcript

# faithfulness means: Did the AI write something that is actually supported by what people said ?

import copy
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from app.domain.minutes import NOT_STATED, Minutes


# it's a complied regular expression object
# its job is to identify individual words and numbers inside a string
# Why do we nned it?
# cos before comparing the transcript with AI-generated minutes, we need to break sentences into individual tokens

# Finds words and numbers, including contractions such as "don't".
_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

# Common words that do not contribute much to checking factual support.
# we can't relie that one cos words can be same but meaning could be different

# have to put another thing

# don't add this now
# Semantic verification
# -> Checks whether the actual meaning of the transcript supports the AI-generated claim

# it's frozen set of common words that are usualy not useful for checking factual support

# The result removes common words that appear in _STOP
_STOP = frozenset("""
a about above after again all also am an and any are as at be because been before being below between both but
can could did do does doing down during each few for from further had has have having he her here hers him his how
i if in into is it its just me more most my no nor not now of off on once only or other our out over own same she
should so some such than that the their them then there these they this those through to too under until up very
was we were what when where which while who whom why will with would you your yours team meeting discussed
discussion agreed decided decision action need needs going next
""".split())

# Converts written numbers into digits so "five" and "5" can match.

# this converts written numbers into numeric strings
# this dict stores words with numeric strings
# like if words contains -> five people need -> we will transfer this five to 5 words
_NUMWORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16",
    "seventeen": "17", "eighteen": "18", "nineteen": "19",
    "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50",
    "hundred": "100",
}


# These are configuration constants:
# WEAK_SUPPORT: minimum lexical support threshold. Below 0.5, a claim receives a warning

# A claim needs at least this much lexical support to avoid a weak-support note.

# This is the minimum score we expect when comparing an AI-generated sentence with the transcript
# this is the threashold for getting the right words transcript to AI-generated like matching words 

# EX: Suppose the checker finds only 2 of those 5 words together in the transcript
# support = 2 / 5 = 0.4 | we fucked up lower then our threshold
WEAK_SUPPORT = 0.5

# WINDOW: the maximum transcript-token distance used when searching for supporting words
# Claim tokens must occur within this many transcript-token positions.

# These words occur within 80 transcript-token positions, so they can contribute to the same support window
# The checker cannot count it together with the words near position 1 if the distance exceeds the configured window.

# WHY ? 
# -> Cos we want supporting words to occur near each other, rather than finding unrelated words scattered throughout a long meeting
# this is only a word-matching score. Even a score of 1.0 doesn't prove that the AI understood the sentence correctly
WINDOW = 80

_UNSTATED_VALUES = frozenset({
    "", "none", "null", "nil", "unknown", "n/a", "na",
    "not specified", "not provided", "unspecified", "tbd",
    "to be determined",
})


def _canonical_optional_fact(value: str) -> str:
    """Map common model placeholders to the single public representation."""
    normalized = value.strip()
    return NOT_STATED if normalized.casefold() in _UNSTATED_VALUES else normalized


# Breaking text into words
# this also convert the written word as a number
# this function accepts a string and returns a list of normalized tokens
def tokens(text: str) -> list[str]:
    """Convert text into normalized tokens."""
    return [_NUMWORDS.get(t, t) for t in _TOKEN.findall(text.lower())]


# Removing unimportant words [ like removing , . mores ]
# this function accepts an iterable of tokens
# it removes:
# words present in _STOP
# Words with two or fewer characters, unless they are numeric
# this one removes useless words
def _content(toks: Iterable[str]) -> list[str]:
    """Remove common words that are not useful for factual comparison."""
    return [t for t in toks if t not in _STOP and (len(t) > 2 or t.isdigit())]



# Checking whether words appear together
# its receives three arguments
# claim   -- > Important words from one AI-generated sentence
# positions   --- > Where those words appear in the original transcripts
# window ---> Maximum distance allowed between supporting words; default is 80
def best_window_support(
    claim: Sequence[str],
    positions: dict[str, list[int]],
    window: int = WINDOW,
) -> float:
    """Find the largest share of distinct claim tokens found together in a transcript window."""

    # Use distinct claim tokens, so repeated words do not inflate the score.

    # this one removes duplicate values from claims
    # claims contains the values after creating tokens ['rahul','dtabase']
    uniq = set(claim)
    if not uniq:
        # if set is empty
        return 1.0

    # more explain:
    # We are collecting every occurrence of every important AI-generated word, along with its position in the orginal transcript. then we sort those occurrences by position so best_window_support() can find words that appear close together
    # Collect every transcript position where a claim token appears.
    # this maybe look different but tis is easy we are trying to find the words that are close together so words can makes sense
    # hits = sorted((p, t) for t in uniq for p in positions.get(t, ()))
    hits = []

    for t in uniq:
        for p in positions.get(t,()):
            hits.append((p,t))
    if not hits:
        return 0.0

    # this is may look different but it's only purpose is getting 80 windows close words
    # so at the end we can calculate the -> for checking whether its words have enough nearby textual support in the transcript
    # Sliding-window state: count token occurrences and track distinct tokens.
    best, left = 0, 0
    counts: dict[str, int] = {}
    distinct = 0

    for right, (pos, tok) in enumerate(hits):
        counts[tok] = counts.get(tok, 0) + 1
        distinct += counts[tok] == 1

        # Move the left edge until the positions fit inside the window.
        while pos - hits[left][0] >= window:
            lt = hits[left][1]
            counts[lt] -= 1
            distinct -= counts[lt] == 0
            left += 1

        best = max(best, distinct)

    # Return the proportion of distinct claim tokens found together.
    return best / len(uniq)


# reporting the result
# its job is to store the result after our MOM project checks the AI-generated minutes against the original transcript

# this one main purpose is the check our Transcripts data Faithfulness
@dataclass
class FaithfulnessReport:
    # Average lexical support across the claims checked.
    score: float

    # Stores warning messages generated by the checker
    # Human-readable warnings produced by the checker.
    notes: list[str] = field(default_factory=list)

    # Number of warnings.
    flagged: int = 0

    # stores how may claims received a support score
    # for example:
    # 1. 2 discussion points
    # 2. 2 decisions
    # 3. 1 action-item description

    # Number of claims that received a support score.
    claims: int = 0


# this is the main function coordinates the entire process:

# 1. makes a deep copy of the AI-generated minutes
# 2. Tokenizes the transcript
# 3. Builds a dictionary of transcript wrds and their positions
# 4. Checks discussion points
# 5. Checks decisions
# 6. Checks action items
# 7. Checks action-item owners
# 8. Checks deadlines
# 9. Calculates the average score
# 10. Returns corrected minutes and a report
def check(
    minutes: Minutes, # MOM generated by the LLM
    transcript: str, # Orginal meeting transcript from speech-to-text
    speaker_labels: Sequence[str], # Names or labels of identified speakers
) -> tuple[Minutes, FaithfulnessReport]: # this returns two things -> 1. Corrected MOM 2. Faithfulness report
    """Return a corrected copy of minutes plus a report. Never mutates the input."""

    # Deep-copy the AI minutes so corrections do not modify the original object.
    out = copy.deepcopy(minutes)

    # Tokenize the original transcript.
    t_tokens = tokens(transcript)
    # set for unique character and quick find word in vocab
    vocab = set(t_tokens)

    # Keep all numeric tokens for checking invented numbers.
    # from vocab its only take the numbers
    numbers = {t for t in vocab if t.isdigit()}

    # Build an index: token -> all positions where it occurs.
    positions: dict[str, list[int]] = {}
    for i, t in enumerate(t_tokens):
        positions.setdefault(t, []).append(i)

    # Normalize speaker labels for case-insensitive matching.
    labels_lc = {s.lower() for s in speaker_labels}

    # those two stores different things:
    # notes -> Warning about unsupported information
    # scores -> Lexical support scores for checked claims
    notes: list[str] = []
    scores: list[float] = []

    def judge(section: str, text: str) -> bool:
        """Score one generated claim and return whether it is grounded enough to publish."""
        toks = tokens(text)
        content = _content(toks)
        if not content:
            # No factual content to score (for example an empty test placeholder).
            return True

        support = best_window_support(content, positions)
        scores.append(support)
        bad_nums = sorted({t for t in toks if t.isdigit() and t not in numbers})
        if bad_nums:
            notes.append(
                f'{section}: "{text[:140]}" mentions '
                f'{", ".join(bad_nums)}, not found in the transcript.'
            )
            return False
        if support < WEAK_SUPPORT:
            notes.append(
                f'{section}: "{text[:140]}" is weakly supported '
                f'by the transcript ({support:.0%}); removed from published minutes.'
            )
            return False
        return True

    # Validate discussion points and decisions first. If one of these claims is
    # rejected, do not let the same claim survive merely because the summary
    # surrounds it with unrelated, well-supported words.
    rejected_claims: list[str] = []

    supported_discussion = []
    for point in out.discussion_points:
        if judge("Discussion point", point):
            supported_discussion.append(point)
        else:
            rejected_claims.append(point)
    out.discussion_points = supported_discussion

    supported_decisions = []
    for decision in out.decisions:
        if judge("Decision", decision):
            supported_decisions.append(decision)
        else:
            rejected_claims.append(decision)
    out.decisions = supported_decisions

    def repeats_rejected_claim(sentence: str) -> bool:
        """Catch a rejected factual claim repeated inside a longer summary sentence."""
        sentence_tokens = set(_content(tokens(sentence)))
        if not sentence_tokens:
            return False

        for rejected in rejected_claims:
            claim_tokens = set(_content(tokens(rejected)))
            if len(claim_tokens) < 2:
                continue

            # Preserve named-entity anchoring: a rejected claim about Paul should
            # not suppress an unrelated sentence that only mentions support.
            proper_names = {
                token.casefold()
                for token in re.findall(r"\b[A-Z][a-zA-Z'-]{2,}\b", rejected)
                if token.casefold() not in _STOP
            }
            if proper_names and not (proper_names & sentence_tokens):
                continue

            overlap = len(claim_tokens & sentence_tokens) / len(claim_tokens)
            if overlap >= 0.4 and len(claim_tokens & sentence_tokens) >= 2:
                notes.append(
                    f'Summary: "{sentence[:140]}" repeats a claim rejected '
                    f'elsewhere in the minutes; removed from published summary.'
                )
                return True
        return False

    # Validate summary sentence-by-sentence, including cross-section consistency.
    summary_sentences = [
        part.strip() for part in re.split(r"(?<=[.!?])\s+", out.summary.strip())
        if part.strip()
    ]
    supported_summary = []
    for sentence in summary_sentences:
        if repeats_rejected_claim(sentence):
            continue
        if judge("Summary", sentence):
            supported_summary.append(sentence)
    out.summary = " ".join(supported_summary) or (
        "No sufficiently transcript-supported summary could be generated."
    )

    # Remove placeholder/unsupported action descriptions. Owners and deadlines
    # are independently normalized and checked below.
    valid_actions = []
    for a in out.action_items:
        a.action = a.action.strip()
        if a.action.casefold() in _UNSTATED_VALUES:
            notes.append('Action item: empty or placeholder action was removed.')
            continue
        if not judge("Action item", a.action):
            continue

        a.owner = _canonical_optional_fact(a.owner)
        a.deadline = _canonical_optional_fact(a.deadline)

        # An owner is acceptable if it is a speaker or is mentioned in the transcript.
        if a.owner != NOT_STATED and a.owner.lower() not in labels_lc:
            owner_tokens = [t for t in tokens(a.owner) if t not in _STOP]
            if not owner_tokens or any(t not in vocab for t in owner_tokens):
                notes.append(
                    f'Action item owner "{a.owner}" is not a speaker and is never '
                    f'mentioned; set to "{NOT_STATED}".'
                )
                a.owner = NOT_STATED

        # A deadline is kept only when its meaningful tokens appear in the transcript.
        if a.deadline != NOT_STATED:
            dl = _content(tokens(a.deadline))
            if dl and any(t not in vocab for t in dl):
                notes.append(
                    f'Deadline "{a.deadline}" for "{a.action[:60]}" is not in '
                    f'the transcript; set to "{NOT_STATED}".'
                )
                a.deadline = NOT_STATED
        valid_actions.append(a)
    out.action_items = valid_actions

    # Calculate the average support score. No claims means score 1.0.
    claims = len(scores)
    score = round(sum(scores) / claims, 3) if claims else 1.0

    # Attach the warnings to the copied minutes.
    out.verification_notes = notes

    # Return both the corrected minutes and the report.
    return out, FaithfulnessReport(
        score=score,
        notes=notes,
        flagged=len(notes),
        claims=claims,
    )
