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
from collections.abc import Callable, Iterable, Sequence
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

STRONG_SUPPORT = 0.75          # support at/above this, on exact wording, is "direct" evidence
BORDERLINE_SUPPORT = 0.35      # below WEAK_SUPPORT but above this, an independent judge (if any) may rescue a claim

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
_FRAMING = frozenset(_stem(w) for w in """
confirmed confirm mentioned mention raised raise noted note stated state said say asked ask question speaker
speakers participant participants member members fully completely specific concrete particular upcoming current
overall regarding concerning during status talked talk attendee attendees stated specified provided given made
reached identified determined established defined recorded
""".split())

_NEG = frozenset("""
not no never cannot without neither nor nothing none hasn't haven't isn't wasn't aren't weren't don't doesn't
didn't won't can't couldn't shouldn't wouldn't hadn't
""".split())
_ABSENCE_VERBS = frozenset(
    "stated specified provided given made reached identified determined established defined decided agreed "
    "committed recorded".split()
)
# A claim that says something was agreed/decided/promised needs more than a question as evidence.
_COMMIT_CLAIM = frozenset(
    "agreed agree decided decide committed commit promised promise assigned approved will shall settled".split()
)
# Words in the transcript that show something really was agreed. "Let's revisit this tomorrow" is a deferral, not a deal.
_COMMIT_EVIDENCE = re.compile(
    r"\b(?:agree[ds]?|decid(?:e|ed)|we['\u2019]ll|i['\u2019]ll|will|yes|deal|commit(?:ted)?|promis(?:e|ed)|approved|"
    r"assign(?:ed)?|let['\u2019]s\s+(?!(?:revisit|discuss|talk|sync|think|circle|check|look|come|table|park|wait|"
    r"review|follow|see|hold)\b)\w+)",
    re.IGNORECASE,
)
_AUX = frozenset("is are was were will has have had been being can should would must".split())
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
    "is was will has had said says agreed asked confirmed mentioned raised committed promised owns leads "
    "handles handling fixing working addressing fixed resolved".split()
)
# Statements about plans/obligations are not contradicted by "it is not done yet".
_MODALS = frozenset("will shall should must need needs going would could can may might".split())


def _norm(t: str) -> str:
    s = _stem(t)
    return _CANON.get(s, s)


def _norm_content(text: str) -> set[str]:
    return {_norm(t) for t in _content(tokens(text))}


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
    for right, (pos, tok) in enumerate(hits):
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
    entities: frozenset[str] = frozenset()   # unseen names / numbers the claim relies on
    negated: bool = False
    commit: bool = False
    kind: str = ""                           # why it was rejected: entity | weak | speech_act | contradicted

    @property
    def ok(self) -> bool:
        return self.status in (DIRECT, PARAPHRASE)


class _Transcript:
    """The transcript, indexed for claim checking."""

    def __init__(self, text: str, speaker_labels: Sequence[str]) -> None:
        self.text = text
        self.raw = tokens(text)
        self.norm = [_norm(t) for t in self.raw]
        self.vocab, self.norm_vocab = set(self.raw), set(self.norm)
        self.numbers = {t for t in self.vocab if t.isdigit()}
        self.pos_raw, self.pos_norm = self._index(self.raw), self._index(self.norm)
        spans = [m.span() for m in _TOKEN_SPAN.finditer(text)]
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
        """Capitalised words (or possessives such as "Paul's") that the transcript never contains."""
        out: list[str] = []
        for m in _NAME.finditer(text):
            word = m.group().split("'")[0]
            low = word.lower()
            possessive = m.group().lower().endswith("'s")
            before = text[: m.start()].rstrip()
            if (not before or before[-1] in ".!?:\n") and not possessive:
                nxt = tokens(text[m.end():m.end() + 30])[:1]
                if not (nxt and nxt[0] in _SUBJECT_VERBS and not low.endswith(_NOUN_ENDINGS)):
                    continue                                    # sentence-initial: only "Paul is ..." counts as a name
            if low in _STOP or low in self.vocab or _norm(low) in self.norm_vocab or low in self.labels:
                continue
            if word not in out:
                out.append(word)
        return out

    def evaluate(self, text: str, judge: ClaimJudge | None = None, *, statement: bool = False) -> _Eval:
        ev = _Eval(text=text)
        if _is_placeholder(text):
            ev.status, ev.scored, ev.kind = PLACEHOLDER, False, ""
            ev.reason = "a placeholder value, not a claim"
            return ev

        toks = tokens(text)
        content = _content(toks)
        if not content:
            ev.status, ev.scored, ev.reason = PARAPHRASE, False, "no factual content to check"
            return ev

        norm = [_norm(t) for t in content]
        w = _weights(norm)
        topic = [t for t in norm if t not in _FRAMING]
        ev.toks = frozenset(topic)
        ev.negated = _polarity(text)
        ev.commit = bool(set(toks) & _COMMIT_CLAIM)

        bad_nums = sorted({t for t in toks if t.isdigit() and t not in self.numbers})
        names = self.unseen_names(text)
        support, span = _best_window(norm, self.pos_norm, w)
        exact, _ = _best_window(content, self.pos_raw, _weights(content))
        ev.support, ev.evidence = support, self.excerpt(span)
        hit = {t for t in set(norm) if span and any(span[0] <= p <= span[1] for p in self.pos_norm.get(t, ()))}
        ev.missing = frozenset(t for t in topic if t not in hit)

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

        # 3. enough word support? (judge may rescue/veto only inside the borderline band)
        verdict = self._ask(judge, text, ev.evidence)
        if verdict == "contradicts":
            ev.status, ev.kind = CONTRADICTED, "contradicted"
            ev.reason = "an independent judge found the transcript contradicts it"
            return ev
        if support < WEAK_SUPPORT:
            if verdict == "entails" and support >= BORDERLINE_SUPPORT:
                ev.status, ev.reason = PARAPHRASE, "weak word overlap, confirmed by an independent judge"
                return ev
            ev.status, ev.kind = UNSUPPORTED, "weak"
            ev.reason = f"weakly supported by the transcript ({support:.0%} of its key words found together)"
            return ev

        # 4. contradiction: same words, opposite meaning
        why = "" if not statement or set(toks) & _MODALS else self._contradiction(ev, norm, topic, w)
        if why:
            ev.status, ev.kind, ev.reason = CONTRADICTED, "contradicted", why
            return ev

        # 5. "agreed/decided/will ..." with only a question as evidence
        if ev.commit and self._question_only(span, topic):
            ev.status, ev.kind = UNSUPPORTED, "speech_act"
            ev.reason = ("claims an agreement or commitment, but the transcript only shows a question or "
                         "suggestion about it")
            return ev

        if exact >= STRONG_SUPPORT:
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

    def _contradiction(self, ev: _Eval, norm: Sequence[str], topic: Sequence[str], w: dict[str, float]) -> str:
        sent = self._best_sentence(_best_window(norm, self.pos_norm, w)[1], topic)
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

    def _question_only(self, span: tuple[int, int] | None, topic: Sequence[str]) -> bool:
        context = self.excerpt(span, pad=1, limit=2000)
        sents = [s for s in _SENT_SPLIT.split(context) if s.strip()]
        want = set(topic)
        overlaps = [(len(want & _norm_content(x)), x) for x in sents]
        best = max((n for n, _ in overlaps), default=0)
        if best < min(2, len(want)):
            return False
        topical = [x for n, x in overlaps if n == best]
        if not all(x.rstrip().endswith("?") for x in topical):
            return False
        return not _COMMIT_EVIDENCE.search(context)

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


def _reappears(ev: _Eval, rej: _Eval) -> bool:
    """Is `ev` the same unsupported claim as `rej`, reworded? Shares the part that made `rej` unsupported."""
    shared = len(ev.toks & rej.toks)
    if rej.kind == "speech_act":
        return ev.commit and shared >= 2
    if rej.kind == "contradicted":
        return ev.negated == rej.negated and shared >= 3
    if rej.kind == "weak":
        if ev.status == DIRECT and ev.support >= STRONG_SUPPORT:
            return False                                       # independently well supported: keep it
        return shared >= 2 and bool(ev.toks & rej.missing)
    return False


def check(
    minutes: Minutes,  # MOM generated by the LLM
    transcript: str,  # Original meeting transcript from speech-to-text
    speaker_labels: Sequence[str],  # Names or labels of identified speakers
    judge: ClaimJudge | None = None,  # Optional independent claim judge; never the generating model
) -> tuple[Minutes, FaithfulnessReport]:
    """Return a corrected copy of minutes plus a report. Never mutates the input."""
    out = copy.deepcopy(minutes)
    tr = _Transcript(transcript, speaker_labels)
    labels_lc = {s.lower() for s in speaker_labels}

    findings: list[ClaimFinding] = []
    notes: list[str] = []
    scores: list[float] = []
    rejected: list[_Eval] = []

    def record(section: str, ev: _Eval, claim: str | None = None) -> bool:
        """Log a verdict; return True when the claim may be published."""
        claim = claim if claim is not None else ev.text
        keep = ev.ok
        if ev.scored:
            scores.append(ev.support)
        findings.append(ClaimFinding(section, claim, ev.status, ev.support, ev.evidence, ev.reason, not keep))
        if not keep:
            notes.append(_note(section, claim, ev))
            if ev.status not in (PLACEHOLDER, REPEATS_REJECTED):
                rejected.append(ev)
        return keep

    # Discussion points, decisions, and action descriptions first: anything rejected here may not
    # reappear in the summary under different wording.
    out.discussion_points = [p for p in out.discussion_points if record("discussion", tr.evaluate(p, judge))]
    out.decisions = [d for d in out.decisions if record("decision", tr.evaluate(d, judge))]

    valid_actions = []
    for a in out.action_items:
        a.action = a.action.strip()
        if a.action.casefold() in _UNSTATED_VALUES:
            notes.append("Action item: empty or placeholder action was removed.")
            continue
        if not record("action", tr.evaluate(a.action, judge)):
            continue
        valid_actions.append(a)

    # Summary: sentence -> claims; each claim stands or falls on its own evidence.
    sentences = [p.strip() for p in re.split(r"(?<=[.!?])\s+", out.summary.strip()) if p.strip()]
    kept_sentences: list[str] = []
    dropped_any = False
    for sentence in sentences:
        claims = split_claims(sentence)
        kept: list[str] = []
        for claim in claims:
            ev = tr.evaluate(claim, judge, statement=True)
            if ev.ok:
                again = next((r for r in rejected if _reappears(ev, r)), None)
                if again is not None:
                    ev.status, ev.kind = REPEATS_REJECTED, ""
                    ev.reason = f'it restates a claim already rejected ("{again.text[:80]}")'
            if record("summary", ev, claim):
                kept.append(claim)
        if len(kept) == len(claims):
            kept_sentences.append(sentence)
        elif kept:
            dropped_any = True
            kept_sentences.extend(_as_sentence(c) for c in kept)
        else:
            dropped_any = True
    if dropped_any and kept_sentences:
        # Sentences were dropped, so the survivor may lean on removed context
        # ("The discussion then shifted to ..."). Make it stand on its own.
        kept_sentences[0] = _strip_dangling_opener(kept_sentences[0])
    out.summary = " ".join(kept_sentences) or (
        "No sufficiently transcript-supported summary could be generated."
    )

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