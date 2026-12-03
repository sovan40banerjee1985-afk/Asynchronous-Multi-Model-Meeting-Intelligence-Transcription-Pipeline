"""Score generated minutes against human-verified gold cases (decisions, action items, hallucinations).

  # run the real model over the cases (needs the worker environment / GPU) and gate on quality
  python -m scripts.evaluate_minutes --cases eval/cases --out eval/report.json \
      --max-hallucinated-decisions 0 --max-invented-deadlines 0 --min-decision-f1 0.8 --min-action-f1 0.7

  # or score minutes you already have, no model needed: <dir>/<case id>.json = {"minutes": {...}, "attendees": [...]}
  python -m scripts.evaluate_minutes --cases eval/cases --predictions eval/predictions

Exit status 1 when any gate fails, so it can guard a release.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.domain import faithfulness
from app.domain.evaluation import CaseScore, GoldCase, aggregate, safe_case_id, score_case
from app.domain.minutes import Minutes


def load_cases(directory: Path) -> list[tuple[GoldCase, str]]:
    cases = []
    for f in sorted(directory.glob("*.json")):
        d = json.loads(f.read_text())
        safe_case_id(d["id"])
        cases.append((GoldCase.from_dict(d), (directory / d["transcript"]).read_text()))
    if not cases:
        raise SystemExit(f"no cases found in {directory}")
    return cases


def generate(cases: list[tuple[GoldCase, str]]) -> dict[str, tuple[Minutes, list[str]]]:
    """Run the production minutes writer (the same code path as the worker) on each transcript."""
    from app.core.config import get_settings
    from app.infra.ml.registry import ModelRegistry
    from app.worker.minutes_writer import MinutesWriter, WriterConfig

    cfg = get_settings()
    llm = ModelRegistry(cfg).llm()
    writer = MinutesWriter(llm, WriterConfig(
        long_tokens=cfg.long_transcript_tokens, chunk_tokens=cfg.chunk_tokens, overlap_tokens=cfg.chunk_overlap_tokens,
        context_chars=cfg.context_notes_chars, max_new=cfg.llm_max_new_tokens, chunk_max_new=cfg.llm_chunk_max_new_tokens))
    out = {}
    for gold, transcript in cases:
        lines = transcript.splitlines()
        speakers = sorted({ln.split("] ", 1)[1].split(":", 1)[0] for ln in lines if "] " in ln})
        minutes = writer.write(meta={"title": gold.id}, speakers=speakers, lines=lines)
        minutes, _ = faithfulness.check(minutes, transcript, speakers)   # score what users would actually see
        out[gold.id] = (minutes, speakers)
        print(f"generated {gold.id}")
    return out


def from_files(directory: Path, cases: list[tuple[GoldCase, str]]) -> dict[str, tuple[Minutes, list[str]]]:
    out = {}
    for gold, _ in cases:
        doc = json.loads((directory / f"{gold.id}.json").read_text())
        out[gold.id] = (Minutes.from_dict(doc["minutes"]), doc.get("attendees", []))
    return out


def show(s: CaseScore) -> None:
    flag = "OK " if s.clean else "BAD"
    print(f"[{flag}] {s.case_id:<28} decisions F1 {s.decisions.f1:.2f}  actions F1 {s.action_items.f1:.2f}  "
          f"attendees F1 {s.attendees.f1:.2f}")
    for label, items in (("hallucinated decision", s.hallucinated_decisions), ("  (restates a non-decision)", s.trap_hits),
                         ("hallucinated action item", s.hallucinated_action_items), ("invented deadline", s.invented_deadlines),
                         ("wrong deadline", s.wrong_deadlines), ("wrong owner", s.wrong_owners),
                         ("MISSED action item", s.missing_action_items), ("MISSED decision", s.missing_decisions)):
        for i in items:
            print(f"        {label}: {i}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=Path, default=Path("eval/cases"))
    ap.add_argument("--predictions", type=Path, help="score existing minutes instead of running the model")
    ap.add_argument("--out", type=Path, default=Path("eval/report.json"))
    ap.add_argument("--max-hallucinated-decisions", type=int)
    ap.add_argument("--max-invented-deadlines", type=int)
    ap.add_argument("--max-hallucinated-actions", type=int)
    ap.add_argument("--min-decision-f1", type=float)
    ap.add_argument("--min-action-f1", type=float)
    args = ap.parse_args()

    cases = load_cases(args.cases)
    preds = from_files(args.predictions, cases) if args.predictions else generate(cases)
    scores = [score_case(preds[g.id][0], preds[g.id][1], g) for g, _ in cases]
    for s in scores:
        show(s)
    agg = aggregate(scores)
    print("\n" + json.dumps(agg, indent=2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"aggregate": agg, "cases": [vars(s) | {"decisions": vars(s.decisions),
                                    "action_items": vars(s.action_items), "attendees": vars(s.attendees)} for s in scores]}, indent=2))

    failures = []
    gates = [("hallucinated_decisions", args.max_hallucinated_decisions, "max"), ("invented_deadlines", args.max_invented_deadlines, "max"),
             ("hallucinated_action_items", args.max_hallucinated_actions, "max")]
    for key, limit, _ in gates:
        if limit is not None and agg[key] > limit:  # type: ignore[operator]
            failures.append(f"{key} = {agg[key]} (limit {limit})")
    for key, limit in (("decisions", args.min_decision_f1), ("action_items", args.min_action_f1)):
        if limit is not None and agg[key]["f1"] < limit:  # type: ignore[index]
            failures.append(f"{key} F1 = {agg[key]['f1']} (minimum {limit})")  # type: ignore[index]
    for f in failures:
        print(f"GATE FAILED: {f}")
    print("ALL GATES PASSED" if not failures and any(v is not None for v in vars(args).values() if isinstance(v, (int, float))) else "")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
