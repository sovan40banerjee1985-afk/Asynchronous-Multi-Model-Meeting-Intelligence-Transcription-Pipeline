"""Safety wrapper around an independent claim judge (for example an NLI model).

The faithfulness checker calls the judge only for borderline claims and treats its answer as advice, never proof:
unseen names/numbers, contradictions and question-only "agreed" claims are decided by hard rules first. This wrapper
makes sure a slow, broken or missing judge can never slow down or fail a job:

- every call has a timeout;
- a whole check() has a time budget;
- the first timeout or error opens a circuit breaker, so later claims skip the judge instead of waiting again;
- every failure path answers ``None`` ("no opinion"), which leaves the rule-based verdict unchanged.

The judge is handed (claim, transcript excerpt). It must never be given text produced by the minutes generator as
evidence; ``faithfulness`` only ever builds the excerpt from the transcript.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass

log = logging.getLogger(__name__)

RawJudge = Callable[[str, str], "str | None"]
VERDICTS = frozenset({"entails", "contradicts", "neutral"})


@dataclass
class JudgeStats:
    calls: int = 0
    timeouts: int = 0
    errors: int = 0
    skipped: int = 0


class GuardedJudge:
    """Callable ``(claim, evidence) -> "entails" | "contradicts" | "neutral" | None`` that cannot raise or hang."""

    def __init__(self, inner: RawJudge, *, timeout_seconds: float, budget_seconds: float) -> None:
        self._inner = inner
        self._timeout = timeout_seconds
        self._deadline = time.monotonic() + budget_seconds
        self._open = False  # circuit breaker: set by the first timeout/error
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="claim-judge")
        self.stats = JudgeStats()

    def __call__(self, claim: str, evidence: str) -> str | None:
        remaining = self._deadline - time.monotonic()
        if self._open or remaining <= 0:
            self.stats.skipped += 1
            return None
        self.stats.calls += 1
        future = self._pool.submit(self._inner, claim, evidence)
        try:
            verdict = future.result(timeout=min(self._timeout, remaining))
        except FutureTimeout:
            self.stats.timeouts += 1
            self._open = True
            future.cancel()
            log.warning("claim judge timed out; continuing with rule-based validation only")
            return None
        except Exception:
            self.stats.errors += 1
            self._open = True
            log.warning("claim judge failed; continuing with rule-based validation only", exc_info=True)
            return None
        return verdict if verdict in VERDICTS else None

    def close(self) -> None:
        # Never wait for a hung inference thread; the worker must move on.
        self._pool.shutdown(wait=False, cancel_futures=True)
