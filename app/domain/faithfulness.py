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
import logging
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

from app.domain.minutes import NOT_STATED, ActionItem, Minutes

log = logging.getLogger(__name__)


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


_OPENER = re.compile(
    r"^(?:(?:the\s+)?(?:discussion|conversation|meeting)\s+(?:then|also|later)\s+(?:shifted|moved|turned)\s+to"
    r"|(?:then|also|additionally|furthermore|moreover|however|next|finally),?)\s+",
    re.IGNORECASE,
)


def _strip_dangling_opener(sentence: str) -> str:
    """Remove a leading connector that refers to a sentence that was removed."""
    m = _OPENER.match(sentence)
    if not m:
        return sentence
    rest = sentence[m.end():].strip()
    if not rest:
        return sentence
    if "shifted" in m.group(0).lower() or "moved" in m.group(0).lower() or "turned" in m.group(0).lower():
        return "The meeting covered " + rest[0].lower() + rest[1:]
    return rest[0].upper() + rest[1:]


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



# ---------------------------------------------------------------------------
# Evidence-based claim validation
#
# The original check scored each claim by how many of its words occurred together in the transcript. That is a
# fair first filter but it confuses *different wording* with *no support* ("fully prepared" vs "ready"), and it
# cannot tell a question from a commitment. The pieces below keep the same lexical core but add:
#   - light stemming + a small synonym table, so paraphrases can match (never a lower threshold);
#   - weights, so attribution/hedge words ("confirmed", "fully", "upcoming") count less than content words;
#   - hard checks for things word overlap can never prove: unseen names/numbers, polarity/antonym contradictions,
#     and "agreed/decided/will" claims whose only transcript evidence is a question;
#   - an evidence excerpt and a status for every claim, so a rejection can be explained.
# It is still heuristic. It is not an entailment model; `judge` lets a caller plug one in for borderline claims.
# ---------------------------------------------------------------------------

def _words(text: str) -> list[str]:
    return text.split()


STRONG_SUPPORT = 0.75          # support at/above this, on exact wording, is "direct" evidence
BORDERLINE_SUPPORT = 0.35      # below WEAK_SUPPORT but above this, an independent judge (if any) may rescue a claim
JUDGE_EVIDENCE_LIMIT = 700     # characters of literal transcript text handed to the judge as its premise
MAX_JUDGE_CANDIDATES = 3       # evidence passages tried per borderline claim (window + best sentences)

DIRECT = "direct"                  # claim's own wording is in the transcript
PARAPHRASE = "paraphrase"          # supported, but through stems/synonyms or only partial wording
UNSUPPORTED = "unsupported"
CONTRADICTED = "contradicted"
REPEATS_REJECTED = "repeats_rejected"
PLACEHOLDER = "placeholder"

# An independent claim judge (for example an NLI model): (claim, transcript_excerpt) -> verdict.
ClaimJudge = Callable[[str, str], "str | None"]       # "entails" | "contradicts" | "neutral" | None


def _stem(t: str) -> str:
    """Very small suffix stripper: enough to equate prepare/prepared/preparing, issue/issues."""
    if t.isdigit() or len(t) <= 3:
        return t
    for suf, rep in (("ies", "y"), ("ied", "y"), ("ing", ""), ("ed", ""), ("ly", ""),
                     ("ness", ""), ("es", ""), ("s", "")):
        if t.endswith(suf) and len(t) - len(suf) >= 3 and not (suf == "s" and t.endswith("ss")):
            t = t[: len(t) - len(suf)] + rep
            break
    return t[:-1] if t.endswith("e") and len(t) > 3 else t


# Words a meeting can use interchangeably. Deliberately small and conservative: each group is one concept.
_SYNONYMS = (
    ("ready", "prepared", "finished", "complete", "completed", "done", "finalized", "finalised"),
    ("fix", "resolve", "solve", "address", "handle", "repair", "patch"),
    ("problem", "issue", "bug", "defect", "glitch"),
    ("backup", "fallback", "contingency"),
    ("timeline", "schedule", "timeframe"),
    ("marketing", "promotional", "promotion", "promo"),
    ("material", "asset", "collateral"),
    ("launch", "release", "rollout"),
    ("customer", "user", "client"),
    ("inquiry", "query", "ticket"),
    ("support", "helpdesk"),
    ("increase", "raise", "grow", "boost"),
    ("decrease", "reduce", "cut", "lower", "shrink"),
    ("approve", "accept"),
    ("reject", "decline", "deny"),
    ("delay", "postpone"),
    ("start", "begin"),
    ("stop", "halt"),
)
_CANON: dict[str, str] = {_stem(w): _stem(g[0]) for g in _SYNONYMS for w in g}


def _norm_word(w: str) -> str:
    s = _stem(w)
    return _CANON.get(s, s)

# Opposites. A claim that uses one side while the matching transcript sentence uses only the other is a contradiction.
_ANTONYMS = tuple(
    (frozenset({_norm_word(a)}), frozenset({_norm_word(b)}))
    for a, b in (("increase", "decrease"), ("approve", "reject"), ("start", "stop"), ("ready", "delay"))
)

# Words that describe *who said what* or soften a statement rather than what the meeting was about. They still
# have to match when they appear in a number/name check, but they carry little weight in the support score.
_FRAMING = frozenset(_stem(w) for w in _words("""
confirmed confirm mentioned mention raised raise noted note stated state said say asked ask question speaker
speakers participant participants member members fully completely specific concrete particular upcoming current
overall regarding concerning during status talked talk attendee attendees stated specified provided given made
reached identified determined established defined recorded
"""))

_NEG = frozenset(_words("""
not no never cannot without neither nor nothing none hasn't haven't isn't wasn't aren't weren't don't doesn't
didn't won't can't couldn't shouldn't wouldn't hadn't
"""))
_ABSENCE_VERBS = frozenset(
    _words(
        "stated specified provided given made reached identified determined established defined decided agreed "
        "committed recorded"
    )
)
# A claim that says something was agreed/decided/promised needs more than a question as evidence.
_COMMIT_CLAIM = frozenset(
    _words("agreed agree decided decide committed commit promised promise assigned approved will shall settled "
    "established finalized finalised"))
# Words in the transcript that show something really was agreed. "Let's revisit this tomorrow" is a deferral, not a deal.
_COMMIT_EVIDENCE = re.compile(
    r"\b(?:agree[ds]?|decid(?:e|ed)|we['\u2019]ll|i['\u2019]ll|will|yes|deal|commit(?:ted)?|promis(?:e|ed)|approved|"
    r"assign(?:ed)?|let['\u2019]s\s+(?!(?:revisit|discuss|talk|sync|think|circle|check|look|come|table|park|wait|"
    r"review|follow|see|hold)\b)\w+)",
    re.IGNORECASE,
)
# A topical sentence that only proposes or floats something. "Sam should review it" is not "Sam agreed to review it".
_SUGGESTION = re.compile(
    r"\b(?:should|could|might|maybe|perhaps|consider|suggest(?:s|ed)?|propos(?:e|es|ed)|how about|what about|ought to|"
    r"wonder(?:ing)?|if we)\b",
    re.IGNORECASE,
)
_AUX = frozenset(_words("is are was were will has have had been being can should would must"))
_PLACEHOLDERS = frozenset(
    re.sub(r"[\W_]+", " ", v).strip().casefold()
    for v in (*_UNSTATED_VALUES, "not stated", "none recorded", "nothing", "no data")
)
_TOKEN_SPAN = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")
_SENT_SPLIT = re.compile(r"(?<=[.?!])\s+|\n+")
_NAME = re.compile(r"\b[A-Z][a-zA-Z'-]{2,}\b")
# A sentence-initial unseen word is only treated as a person when it is followed by a verb and does not look like a
# common noun ("Status is green", "Budgeting was discussed" are not people).
_NOUN_ENDINGS = ("ion", "ment", "ness", "ity", "ing", "ship", "ance", "ence", "age", "ers", "ors", "ics", "s")
_SUBJECT_VERBS = frozenset(
    _words(
        "is was will has had said says agreed asked confirmed mentioned raised committed promised owns leads "
        "handles handling fixing working addressing fixed resolved to should must needs can could would wants plans"
    )
)
# Statements about plans/obligations are not contradicted by "it is not done yet".
_MODALS = frozenset(_words("will shall should must need needs going would could can may might"))


def _norm(t: str) -> str:
    s = _stem(t)
    return _CANON.get(s, s)


def _toks(text: str) -> list[str]:
    """tokens() that treats Paul's / Paul\u2019s as "paul" (same token count, so transcript offsets stay valid)."""
    return [t[:-2] if t.endswith("'s") else t for t in tokens(text.replace("\u2019", "'"))]


def _norm_content(text: str) -> set[str]:
    return {_norm(t) for t in _content(_toks(text))}


def _names_in(text: str) -> list[str]:
    """Capitalised words that look like people/places: mid-sentence, possessive (Paul's / Paul\u2019s), or a
    sentence-initial subject directly before a verb ("Paul is ..."). Independent of what the transcript contains."""
    text = text.replace("\u2019", "'")
    out: list[str] = []
    for m in _NAME.finditer(text):
        word = m.group().split("'")[0]
        low = word.lower()
        if low in _STOP:
            continue
        possessive = m.group().lower().endswith("'s")
        before = text[: m.start()].rstrip()
        if (not before or before[-1] in ".!?:\n") and not possessive:
            nxt = tokens(text[m.end() : m.end() + 30])[:1]
            if not (nxt and nxt[0] in _SUBJECT_VERBS and not low.endswith(_NOUN_ENDINGS)):
                continue                                        # sentence-initial: only "Paul is ..." counts as a name
        if word not in out:
            out.append(word)
    return out


def _is_placeholder(text: str) -> bool:
    return re.sub(r"[\W_]+", " ", text).strip().casefold() in _PLACEHOLDERS


def _polarity(text: str) -> bool:
    """True when the text is negated (odd number of negation cues)."""
    return sum(t in _NEG for t in tokens(text.replace("\u2019", "'"))) % 2 == 1


def _weights(norm_tokens: Iterable[str]) -> dict[str, float]:
    return {t: 0.25 if t in _FRAMING else 1.0 for t in norm_tokens}


def _best_window(
    claim: Sequence[str],
    positions: dict[str, list[int]],
    weights: dict[str, float] | None = None,
    window: int = WINDOW,
) -> tuple[float, tuple[int, int] | None]:
    """Largest weighted share of distinct claim tokens found together in a transcript window, and where."""
    w = weights or {}
    uniq = set(claim)
    total = sum(w.get(t, 1.0) for t in uniq)
    if not uniq or total == 0:
        return 1.0, None
    hits = sorted((p, t) for t in uniq for p in positions.get(t, ()))
    if not hits:
        return 0.0, None
    best, span, left, cur = 0.0, None, 0, 0.0
    counts: dict[str, int] = {}
    for pos, tok in hits:
        counts[tok] = counts.get(tok, 0) + 1
        if counts[tok] == 1:
            cur += w.get(tok, 1.0)
        while pos - hits[left][0] >= window:
            lt = hits[left][1]
            counts[lt] -= 1
            if counts[lt] == 0:
                cur -= w.get(lt, 1.0)
            left += 1
        if cur > best + 1e-9:
            best, span = cur, (hits[left][0], pos)
    return min(1.0, round(best / total, 6)), span


def best_window_support(
    claim: Sequence[str],
    positions: dict[str, list[int]],
    window: int = WINDOW,
) -> float:
    """Find the largest share of distinct claim tokens found together in a transcript window."""
    return _best_window(claim, positions, None, window)[0]


def _sent_start(text: str, i: int) -> int:
    j = max(text.rfind(c, 0, max(i, 0)) for c in ".?!\n")
    return j + 1


def _sent_end(text: str, i: int) -> int:
    ends = [k for k in (text.find(c, i) for c in ".?!\n") if k >= 0]
    return min(ends) + 1 if ends else len(text)


def _clip(text: str, limit: int = 260) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "\u2026"


@dataclass
class ClaimFinding:
    """What the checker concluded about one claim, with the transcript text it relied on."""
    section: str
    claim: str
    status: str
    support: float
    evidence: str
    reason: str
    removed: bool
    # Diagnostics (additive, defaulted so existing constructors keep working). None of these hold transcript text.
    decision: str = ""                                          # "kept" | "removed"
    missing: list[str] = field(default_factory=list)            # claim content words absent from the evidence window
    unsupported_entities: list[str] = field(default_factory=list)   # names / numbers the transcript does not contain
    judge: str | None = None                                    # independent judge verdict, None if not consulted


@dataclass
class _Eval:
    text: str
    status: str = UNSUPPORTED
    support: float = 0.0
    evidence: str = ""
    reason: str = ""
    scored: bool = True
    toks: frozenset[str] = frozenset()       # normalized, non-framing content tokens
    missing: frozenset[str] = frozenset()    # claim tokens absent from the best-supporting window
    absent: frozenset[str] = frozenset()     # claim tokens that appear nowhere in the transcript
    entities: frozenset[str] = frozenset()   # unseen names / numbers the claim relies on
    names: frozenset[str] = frozenset()      # every name the claim mentions (normalised), seen or not
    negated: bool = False
    commit: bool = False
    kind: str = ""                           # why it was rejected: entity | weak | speech_act | contradicted
    judge: str | None = None                 # verdict of the independent judge, if it was consulted

    @property
    def ok(self) -> bool:
        return self.status in (DIRECT, PARAPHRASE)


@dataclass(frozen=True)
class _Cand:
    """One passage of the transcript a claim might rest on. Always literal transcript text, never generated text."""
    premise: str      # what the judge is shown
    core: str         # the single sentence the claim is compared with by the hard rules
    context: str      # core plus its neighbouring sentences, for the question/commitment rule

    @property
    def single(self) -> bool:
        """The judge was shown exactly one sentence, so its verdict can be tied to that sentence."""
        return self.premise == _clip(self.core, JUDGE_EVIDENCE_LIMIT)


class _Transcript:
    """The transcript, indexed for claim checking."""

    def __init__(self, text: str, speaker_labels: Sequence[str]) -> None:
        self.text = text
        self.raw = _toks(text)
        self.norm = [_norm(t) for t in self.raw]
        self.vocab, self.norm_vocab = set(self.raw), set(self.norm)
        self.numbers = {t for t in self.vocab if t.isdigit()}
        self.pos_raw, self.pos_norm = self._index(self.raw), self._index(self.norm)
        spans = [m.span() for m in _TOKEN_SPAN.finditer(text.replace("\u2019", "'"))]
        self.spans = spans if len(spans) == len(self.raw) else []      # positions must line up with tokens
        self.labels = {t for s in speaker_labels for t in tokens(s)}
        self.sents = [x for x in _SENT_SPLIT.split(text) if x.strip()]
        self.sent_norm = [_norm_content(x) for x in self.sents]

    @staticmethod
    def _index(toks: Sequence[str]) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {}
        for i, t in enumerate(toks):
            out.setdefault(t, []).append(i)
        return out

    def excerpt(self, span: tuple[int, int] | None, pad: int = 0, limit: int = 260) -> str:
        if not self.spans or span is None:
            return ""
        s, e = self.spans[span[0]][0], self.spans[span[1]][1]
        s, e = _sent_start(self.text, s), _sent_end(self.text, e)
        for _ in range(pad):
            s, e = _sent_start(self.text, s - 1), _sent_end(self.text, e)
        out = re.sub(r"\s+", " ", self.text[s:e]).strip()
        return out if len(out) <= limit else out[: limit - 1].rstrip() + "\u2026"

    def unseen_names(self, text: str) -> list[str]:
        """Names (see _names_in) that the transcript never contains and that are not speakers."""
        return [
            n for n in _names_in(text)
            if not (n.lower() in self.vocab or _norm(n.lower()) in self.norm_vocab or n.lower() in self.labels)
        ]

    def evaluate(self, text: str, judge: ClaimJudge | None = None, *, statement: bool = False) -> _Eval:
        ev = _Eval(text=text)
        if _is_placeholder(text):
            ev.status, ev.scored, ev.kind = PLACEHOLDER, False, ""
            ev.reason = "a placeholder value, not a claim"
            return ev

        toks = _toks(text)
        content = _content(toks)
        if not content:
            ev.status, ev.scored, ev.reason = PARAPHRASE, False, "no factual content to check"
            return ev

        norm = [_norm(t) for t in content]
        w = _weights(norm)
        topic = [t for t in norm if t not in _FRAMING]
        ev.toks = frozenset(topic)
        ev.names = frozenset(_norm(n.lower()) for n in _names_in(text))
        ev.negated = _polarity(text)
        ev.commit = bool(set(toks) & _COMMIT_CLAIM)

        bad_nums = sorted({t for t in toks if t.isdigit() and t not in self.numbers})
        names = self.unseen_names(text)
        support, span = _best_window(norm, self.pos_norm, w)
        exact, _ = _best_window(content, self.pos_raw, _weights(content))
        ev.support, ev.evidence = support, self.excerpt(span)
        hit = {t for t in set(norm) if span and any(span[0] <= p <= span[1] for p in self.pos_norm.get(t, ()))}
        ev.missing = frozenset(t for t in topic if t not in hit)
        ev.absent = frozenset(t for t in topic if t not in self.norm_vocab)

        # 1. things lexical overlap can never excuse
        if bad_nums:
            ev.entities = frozenset(bad_nums)
            ev.status, ev.kind = UNSUPPORTED, "entity"
            ev.reason = f"mentions {', '.join(bad_nums)}, not found in the transcript"
            return ev
        if names:
            ev.entities = frozenset(n.lower() for n in names)
            ev.status, ev.kind = UNSUPPORTED, "entity"
            ev.reason = "names " + ", ".join(names) + ", who never appears in the transcript"
            return ev

        # 2. claims that something was NOT stated/decided are checked against what the transcript does say
        if ev.negated and set(toks) & _ABSENCE_VERBS:
            return self._absence(ev, norm, topic, content)

        # 3. enough word support? A judge may only (a) veto, or (b) lift a claim out of the borderline band. Rescue
        #    never returns early: the entity-in-evidence, contradiction and question-only rules below still apply.
        #    The judge is shown literal transcript passages chosen for this claim (see _candidates), not just the
        #    lexical window, and is not consulted at all below BORDERLINE_SUPPORT (nothing it said could matter).
        verdict, cand = self._judge_claim(judge, text, span, norm=norm, topic=topic, w=w, support=support)
        ev.judge = verdict
        if verdict == "contradicts":
            ev.status, ev.kind = CONTRADICTED, "contradicted"
            ev.reason = "an independent judge found the transcript contradicts it"
            if cand is not None:
                ev.evidence = _clip(cand.core)
            return ev
        rescued = False
        if support < WEAK_SUPPORT:
            if verdict == "entails" and cand is not None and support >= BORDERLINE_SUPPORT:
                rescued = True                                  # provisional: the rules below still decide
            else:
                ev.status, ev.kind = UNSUPPORTED, "weak"
                ev.reason = f"weakly supported by the transcript ({support:.0%} of its key words found together)"
                return ev

        # 4. contradiction: same words, opposite meaning (also against the sentence a rescue relied on)
        why = ""
        if statement and not set(toks) & _MODALS:
            why = self._contradiction(ev, norm, topic, w)
            if not why and rescued and cand is not None:
                why = self._contradiction(ev, norm, topic, w, sent=cand.core)
        if why:
            ev.status, ev.kind, ev.reason = CONTRADICTED, "contradicted", why
            return ev

        # 5. "agreed/decided/will ..." with only a question as evidence
        if ev.commit and (self._question_only(span, topic)
                          or (rescued and cand is not None and self._question_only(None, topic, context=cand.context))):
            ev.status, ev.kind = UNSUPPORTED, "speech_act"
            ev.reason = ("claims an agreement or commitment, but the transcript only shows a question or "
                         "suggestion about it")
            return ev

        if rescued and cand is not None:
            refusal = self._rescue_refusal(ev, toks, norm, w, cand)
            if refusal:
                ev.status, ev.kind = UNSUPPORTED, "weak"
                ev.reason = (f"weakly supported by the transcript ({support:.0%} of its key words found together); "
                             f"the judge's entailment was not accepted because {refusal}")
                return ev
            ev.evidence = _clip(cand.core)                      # the passage the judge actually entailed it from
        if rescued:
            ev.status = PARAPHRASE
            ev.reason = (f"weak word overlap ({support:.0%}), but an independent judge confirmed that a transcript "
                         "sentence entails it")
        elif exact >= STRONG_SUPPORT:
            ev.status, ev.reason = DIRECT, "its wording appears in the transcript"
        else:
            ev.status, ev.reason = PARAPHRASE, "supported by the transcript in different wording"
        return ev

    # -- helpers ---------------------------------------------------------------------------------------------
    @staticmethod
    def _ask(judge: ClaimJudge | None, claim: str, evidence: str) -> str | None:
        if judge is None or not evidence:
            return None
        try:
            verdict = judge(claim, evidence)
        except Exception:                                       # a flaky judge must never fail a job
            return None
        return verdict if verdict in ("entails", "contradicts", "neutral") else None

    def _best_sentence(self, span: tuple[int, int] | None, topic: Sequence[str]) -> str:
        sents = [s for s in _SENT_SPLIT.split(self.excerpt(span, pad=1, limit=2000)) if s.strip()]
        want = set(topic)
        return max(sents, key=lambda s: len(want & _norm_content(s)), default="")

    def _candidates(
        self, span: tuple[int, int] | None, norm: Sequence[str], topic: Sequence[str], w: dict[str, float]
    ) -> list[_Cand]:
        """Transcript passages the claim could rest on: the lexical window first, then the sentences that share the
        most (weighted) topic words with it, wherever they are. A paraphrase's evidence is a sentence, and the
        window that maximises word hits is not always that sentence. Every passage is literal transcript text."""
        out: list[_Cand] = []
        window = self.excerpt(span, limit=JUDGE_EVIDENCE_LIMIT)
        if window:
            out.append(_Cand(window, self._best_sentence(span, topic) or window, self.excerpt(span, pad=1, limit=2000)))
        uniq = set(norm)
        total = sum(w.get(t, 1.0) for t in uniq) or 1.0
        scored = []
        for i, ns in enumerate(self.sent_norm):
            if not any(t in ns and t not in _FRAMING for t in uniq):
                continue                                        # no anchor word: nothing ties this sentence to the claim
            scored.append((sum(w.get(t, 1.0) for t in uniq if t in ns) / total, -i, i))
        for _, _, i in sorted(scored, reverse=True):
            core = re.sub(r"\s+", " ", self.sents[i]).strip()
            nearby = self.sents[max(i - 1, 0): i + 2]
            cand = _Cand(_clip(core, JUDGE_EVIDENCE_LIMIT), core, re.sub(r"\s+", " ", " ".join(nearby)).strip())
            if all(cand.core != c.core for c in out):
                out.append(cand)
            if len(out) >= MAX_JUDGE_CANDIDATES:
                break
        return out

    def _judge_claim(
        self, judge: ClaimJudge | None, text: str, span: tuple[int, int] | None, *, norm: Sequence[str],
        topic: Sequence[str], w: dict[str, float], support: float,
    ) -> tuple[str | None, _Cand | None]:
        """Ask the independent judge about the passages this claim could rest on.

        Any "contradicts" wins (a veto). "entails" counts only if no passage contradicts, and (because it may lift a
        weak claim) only when it was given about a single sentence, so the name/number/polarity rules can be applied to
        the very sentence it relied on. Already-supported claims (>= WEAK_SUPPORT) are asked about the lexical window
        only, since the judge can only veto them.
        """
        if judge is None or support < BORDERLINE_SUPPORT:
            return None, None
        cands = self._candidates(span, norm, topic, w)
        if support >= WEAK_SUPPORT:
            cands = cands[:1]
        entailing, answered = None, False
        for c in cands:
            v = self._ask(judge, text, c.premise)
            answered = answered or v is not None
            if v == "contradicts":
                return v, c
            if v == "entails" and entailing is None and c.single:
                entailing = c
        if entailing is not None:
            return "entails", entailing
        return ("neutral" if answered else None), None

    @staticmethod
    def _rescue_refusal(
        ev: _Eval, toks: Sequence[str], norm: Sequence[str], w: dict[str, float], cand: _Cand
    ) -> str:
        """Why a judge's "entails" may not lift this borderline claim ("" if it may). The judge cannot invent
        evidence: the claim's numbers and names must be in the very passage it relied on, and polarity must agree."""
        uniq = set(norm)
        have_sent = _norm_content(cand.core)
        if sum(w.get(t, 1.0) for t in uniq if t in have_sent) / (sum(w.get(t, 1.0) for t in uniq) or 1.0) < BORDERLINE_SUPPORT:
            return "that sentence shares too little of the claim's wording to be its evidence"
        have = _toks(cand.core)
        have_norm = {_norm(t) for t in have}
        if {t for t in toks if t.isdigit()} - set(have):
            return "a number in the claim is not in that passage"
        if any(n not in have_norm for n in ev.names):
            return "a name in the claim is not in that passage"
        if _polarity(cand.core) != ev.negated:
            return "the passage and the claim differ in polarity (negation)"
        return ""

    def _contradiction(
        self, ev: _Eval, norm: Sequence[str], topic: Sequence[str], w: dict[str, float], sent: str = ""
    ) -> str:
        sent = sent or self._best_sentence(_best_window(norm, self.pos_norm, w)[1], topic)
        if not sent:
            return ""
        sent_norm = _norm_content(sent)
        total = sum(w[t] for t in set(topic)) or 1.0
        overlap = sum(w[t] for t in set(topic) if t in sent_norm) / total
        if overlap >= 0.8 and _polarity(sent) != ev.negated:
            return ("the transcript says the opposite: "
                    + ("it is stated positively there" if ev.negated else "it is negated there")
                    + f' ("{sent.strip()[:120]}")')
        claim_set = set(norm)
        for a, b in _ANTONYMS:
            for x, y in ((a, b), (b, a)):
                if claim_set & x and sent_norm & y and not (sent_norm & x) and not (claim_set & y):
                    return f'the transcript uses the opposite meaning ("{sent.strip()[:120]}")'
        return ""

    def _question_only(self, span: tuple[int, int] | None, topic: Sequence[str], context: str = "") -> bool:
        context = context or self.excerpt(span, pad=1, limit=2000)
        sents = [s for s in _SENT_SPLIT.split(context) if s.strip()]
        want = set(topic)
        overlaps = [(len(want & _norm_content(x)), x) for x in sents]
        best = max((n for n, _ in overlaps), default=0)
        if best < min(2, len(want)):
            return False
        topical = [x for n, x in overlaps if n == best]
        if not all(x.rstrip().endswith("?") or _SUGGESTION.search(x) for x in topical):
            return False
        if _COMMIT_EVIDENCE.search(context):
            return False
        # The agreement may come a few turns after the question/suggestion: look wherever the topic is spoken about.
        need = min(2, len(want))
        for i, ns in enumerate(self.sent_norm):
            if len(want & ns) >= need and _COMMIT_EVIDENCE.search(" ".join(self.sents[max(i - 1, 0): i + 2])):
                return False
        return True

    def _absence(self, ev: _Eval, norm: Sequence[str], topic: Sequence[str], content: Sequence[str]) -> _Eval:
        """'No plan was stated': fine if the topic was raised but never settled; wrong if it was agreed."""
        subject = [t for t in topic if t not in _FRAMING and t not in {_norm(v) for v in _ABSENCE_VERBS}]
        if not subject:
            ev.status, ev.scored, ev.reason = PARAPHRASE, False, "an absence claim with nothing specific to check"
            return ev
        support, span = _best_window(subject, self.pos_norm)
        ev.support, ev.evidence = support, self.excerpt(span)
        if support < WEAK_SUPPORT:
            ev.status, ev.kind = UNSUPPORTED, "weak"
            ev.reason = "the topic it says was not settled never appears in the transcript"
            return ev
        want, need = set(subject), min(2, len(set(subject)))
        for i, ns in enumerate(self.sent_norm):
            if len(want & ns) >= need:
                near = " ".join(self.sents[max(i - 1, 0): i + 2])
                if _COMMIT_EVIDENCE.search(near):
                    ev.status, ev.kind = CONTRADICTED, "contradicted"
                    ev.reason = "the transcript near that topic contains an agreement or commitment"
                    return ev
        ev.status, ev.reason = PARAPHRASE, "the topic is raised in the transcript but no agreement follows"
        return ev


# ---------------------------------------------------------------------------
# Claim splitting
# ---------------------------------------------------------------------------

_HARD_SPLIT = re.compile(r";\s+|,?\s+(?:but|while|whereas|although|though)\s+", re.IGNORECASE)
_AND_SPLIT = re.compile(
    r",?\s+and\s+(?=(?:the|a|an|it|they|we|he|she|there|this|that|these|those|someone)\b)", re.IGNORECASE
)


def _n_content(text: str) -> int:
    return len(_content(tokens(text)))


def _split_on(pattern: re.Pattern[str], text: str, *, need_clause: bool) -> list[str]:
    parts, last = [], 0
    for m in pattern.finditer(text):
        left, right = text[last:m.start()], text[m.end():]
        ok = _n_content(left) >= (3 if need_clause else 2) and _n_content(right) >= (3 if need_clause else 2)
        if need_clause:
            ok = ok and bool(set(tokens(right)) & _AUX)
        if ok:
            parts.append(left)
            last = m.end()
    parts.append(text[last:])
    return [p.strip(" ,;") for p in parts if p.strip(" ,;")]


def split_claims(sentence: str) -> list[str]:
    """Split a summary sentence into separately checkable claims, only where both sides stand on their own."""
    out: list[str] = []
    for part in _split_on(_HARD_SPLIT, sentence.strip().rstrip("."), need_clause=False):
        out.extend(_split_on(_AND_SPLIT, part, need_clause=True))
    return out or [sentence.strip()]


def _as_sentence(part: str) -> str:
    part = part.strip(" ,;")
    part = part[:1].upper() + part[1:]
    return part if part.endswith((".", "!", "?")) else part + "."


# ---------------------------------------------------------------------------
# Report + the check itself
# ---------------------------------------------------------------------------

@dataclass
class FaithfulnessReport:
    # Average lexical/semantic support across the claims checked.
    score: float
    # Human-readable warnings produced by the checker.
    notes: list[str] = field(default_factory=list)
    # Number of warnings.
    flagged: int = 0
    # Number of claims that received a support score.
    claims: int = 0
    # Per-claim detail (status, support, evidence, reason). Additive: older consumers can ignore it.
    findings: list[ClaimFinding] = field(default_factory=list)


_SECTION = {"summary": "Summary", "discussion": "Discussion point", "decision": "Decision", "action": "Action item"}


def _note(section: str, claim: str, ev: _Eval) -> str:
    where = _SECTION[section]
    shown = claim if len(claim) <= 200 else claim[:199].rstrip() + "\u2026"
    if ev.status == REPEATS_REJECTED:
        return f'{where} claim removed ({ev.status.replace("_", " ")}): "{shown}" \u2014 {ev.reason}.'
    if ev.status == PLACEHOLDER:
        return f'{where} removed (placeholder): "{shown}" \u2014 {ev.reason}.'
    return f'{where} claim removed ({ev.status}, {ev.support:.0%} support): "{shown}" \u2014 {ev.reason}.'


def _reappears(ev: _Eval, rej: _Eval, speakers: frozenset[str] = frozenset()) -> bool:
    """Is `ev` the same unsupported claim as `rej`, reworded? Shares the part that made `rej` unsupported."""
    shared = len(ev.toks & rej.toks)
    # The same outsider (Paul) doing the same thing, in any section, however it is worded. Only a name the transcript
    # never contains makes the claim itself unpublishable; a person who IS in the transcript (a speaker, or someone
    # mentioned) whose claim was merely weak or had a bad number is not a reason to remove other claims about them.
    unseen = frozenset(_norm(n) for n in rej.entities)
    people = (ev.names & rej.names & unseen) - speakers
    if people and rej.kind == "entity" and len((ev.toks & rej.toks) - people) >= 1:
        return True
    if rej.kind == "speech_act":
        return ev.commit and shared >= 2
    if rej.kind == "contradicted":
        return ev.negated == rej.negated and shared >= 3
    if rej.kind == "weak":
        if ev.status == DIRECT and ev.support >= STRONG_SUPPORT:
            return False                                       # directly evidenced in the transcript: a topic, keep it
        if shared >= 2 and ev.toks & rej.absent:
            return True                                        # carries the part of the claim the transcript lacks
        return shared >= 3 and shared >= 0.6 * min(len(ev.toks), len(rej.toks))   # essentially the same claim
    return False


@dataclass
class _Unit:
    """One checkable claim in one section, with a handle to what must be removed if it is rejected."""
    section: str
    text: str
    ev: _Eval
    ref: ActionItem | None = None                               # the ActionItem for action units


def _reconcile(units: list[_Unit], speakers: frozenset[str]) -> None:
    """Cross-section consistency: a claim rejected anywhere may not be published anywhere else, reworded or not.

    Only independent rejections count as sources (a claim removed for restating another is not itself a source),
    so this is order-independent and cannot chain into removing whole topics.
    """
    sources = [u for u in units if not u.ev.ok and u.ev.status not in (PLACEHOLDER, REPEATS_REJECTED)]
    for u in units:
        if not u.ev.ok:
            continue
        for src in sources:
            if src is not u and _reappears(u.ev, src.ev, speakers):
                u.ev.status, u.ev.kind = REPEATS_REJECTED, ""
                u.ev.reason = (
                    f'it restates a claim already rejected from the {_SECTION[src.section]} list: '
                    f'"{src.text[:80]}"'
                )
                break


def check(
    minutes: Minutes,  # MOM generated by the LLM
    transcript: str,  # Original meeting transcript from speech-to-text
    speaker_labels: Sequence[str],  # Names or labels of identified speakers
    judge: ClaimJudge | None = None,  # Optional independent claim judge; never the generating model
) -> tuple[Minutes, FaithfulnessReport]:
    """Return a corrected copy of minutes plus a report. Never mutates the input.

    Every claim in every section (summary clauses, discussion points, decisions, action descriptions) goes through
    the same evidence check. Verdicts are then reconciled across sections, and the published text and the warnings
    are both built from the final verdicts, so a claim is either published or reported as removed, never both.
    """
    out = copy.deepcopy(minutes)
    tr = _Transcript(transcript, speaker_labels)
    labels_lc = {s.lower() for s in speaker_labels}
    speakers = frozenset(_norm(t) for t in tr.labels)

    def unit(section: str, text: str, ref: ActionItem | None = None, *, statement: bool = False) -> _Unit:
        return _Unit(section, text, tr.evaluate(text, judge, statement=statement), ref)

    discussion = [unit("discussion", p) for p in out.discussion_points]
    decisions = [unit("decision", d) for d in out.decisions]
    actions: list[_Unit | str] = []                              # a str is a ready-made note (placeholder action)
    for a in out.action_items:
        a.action = a.action.strip()
        if a.action.casefold() in _UNSTATED_VALUES:
            actions.append("Action item: empty or placeholder action was removed.")
        else:
            actions.append(unit("action", a.action, a))
    sentences = [p.strip() for p in re.split(r"(?<=[.!?])\s+", out.summary.strip()) if p.strip()]
    summary = [[unit("summary", c, statement=True) for c in split_claims(sent)] for sent in sentences]

    action_units = [entry for entry in actions if isinstance(entry, _Unit)]
    all_units = [*discussion, *decisions, *action_units, *(u for sent in summary for u in sent)]
    _reconcile(all_units, speakers)

    # Findings, scores and warnings all come from the final verdicts, in section order.
    findings: list[ClaimFinding] = []
    notes: list[str] = []
    scores: list[float] = []

    def report_unit(u: _Unit) -> None:
        keep = u.ev.ok
        if u.ev.scored:
            scores.append(u.ev.support)
        findings.append(ClaimFinding(
            u.section, u.text, u.ev.status, u.ev.support, u.ev.evidence, u.ev.reason, not keep,
            decision="kept" if keep else "removed",
            missing=sorted(u.ev.missing),
            unsupported_entities=sorted(u.ev.entities),
            judge=u.ev.judge,
        ))
        if not keep:
            notes.append(_note(u.section, u.text, u.ev))
            # Structured and free of transcript/claim text: enough to tell *why* without leaking meeting content.
            log.info("faithfulness claim removed", extra={
                "claim_section": u.section, "claim_status": u.ev.status, "claim_kind": u.ev.kind or u.ev.status,
                "claim_support": round(u.ev.support, 3), "claim_chars": len(u.text),
                "claim_missing_words": len(u.ev.missing), "claim_unseen_entities": len(u.ev.entities),
                "claim_judge": u.ev.judge,
            })

    for u in (*discussion, *decisions):
        report_unit(u)
    for entry in actions:
        if isinstance(entry, str):
            notes.append(entry)
        else:
            report_unit(entry)
    for sent in summary:
        for u in sent:
            report_unit(u)

    out.discussion_points = [u.text for u in discussion if u.ev.ok]
    out.decisions = [u.text for u in decisions if u.ev.ok]
    valid_actions = [u.ref for u in action_units if u.ev.ok and u.ref is not None]

    kept_sentences: list[str] = []
    dropped_any = False
    for idx, sent in enumerate(summary):
        kept = [u.text for u in sent if u.ev.ok]
        if len(kept) == len(sent):
            kept_sentences.append(sentences[idx])
        else:
            dropped_any = True
            kept_sentences.extend(_as_sentence(c) for c in kept)
    if dropped_any and kept_sentences:
        # Sentences were dropped, so the survivor may lean on removed context
        # ("The discussion then shifted to ..."). Make it stand on its own.
        kept_sentences[0] = _strip_dangling_opener(kept_sentences[0])
    out.summary = " ".join(kept_sentences)
    if not out.summary:
        # Every summary sentence was rejected (or the summary was empty). Rather than publish nothing, reuse only
        # claims that independently passed the same evidence check in other sections; no new wording is invented.
        verified_decisions = [u.text for u in decisions if u.ev.ok]
        verified_points = [u.text for u in discussion if u.ev.ok][:3]
        parts = []
        if verified_decisions:
            parts.append("Decisions: " + "; ".join(t.strip().rstrip(".") for t in verified_decisions) + ".")
        if verified_points:
            parts.append("Discussion covered: " + "; ".join(t.strip().rstrip(".") for t in verified_points) + ".")
        rejected_for_real = any(not u.ev.ok and u.ev.status != PLACEHOLDER for sent in summary for u in sent)
        if parts and rejected_for_real:
            out.summary = " ".join(parts)
            notes.append("Summary was rebuilt from independently verified decisions and discussion points because "
                         "no summary sentence could be verified against the transcript.")
        else:
            out.summary = "No sufficiently transcript-supported summary could be generated."

    # Owners and deadlines are independently normalized and checked.
    for a in valid_actions:
        a.owner = _canonical_optional_fact(a.owner)
        a.deadline = _canonical_optional_fact(a.deadline)

        # An owner is acceptable if it is a speaker or is mentioned in the transcript.
        if a.owner != NOT_STATED and a.owner.lower() not in labels_lc:
            owner_tokens = [t for t in tokens(a.owner) if t not in _STOP]
            if not owner_tokens or any(t not in tr.vocab for t in owner_tokens):
                notes.append(
                    f'Action item owner "{a.owner}" is not a speaker and is never '
                    f'mentioned; set to "{NOT_STATED}".'
                )
                a.owner = NOT_STATED

        # A deadline is kept only when its meaningful tokens appear in the transcript.
        if a.deadline != NOT_STATED:
            dl = _content(tokens(a.deadline))
            if dl and any(t not in tr.vocab for t in dl):
                notes.append(
                    f'Deadline "{a.deadline}" for "{a.action[:60]}" is not in '
                    f'the transcript; set to "{NOT_STATED}".'
                )
                a.deadline = NOT_STATED
    out.action_items = valid_actions

    claims_n = len(scores)
    score = round(sum(scores) / claims_n, 3) if claims_n else 1.0
    out.verification_notes = notes
    return out, FaithfulnessReport(score=score, notes=notes, flagged=len(notes), claims=claims_n, findings=findings)