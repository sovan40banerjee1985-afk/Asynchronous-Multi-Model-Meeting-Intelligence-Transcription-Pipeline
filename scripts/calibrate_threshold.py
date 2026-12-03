"""Calibrate speaker naming on YOUR recordings: pick MATCH_THRESHOLD and MATCH_MARGIN from measurements.

The default threshold (0.35) is a guess. Whether it is safe depends on your microphones, rooms, codecs and languages.

Manifest (JSON). Every clip must contain ONLY that person speaking (10-60 s each); clips should come from realistic
meetings, NOT from the enrolment session. Use 8+ people and several clips each:
  {"people": [
     {"name": "asha", "enroll": "asha_enroll.wav", "clips": ["asha_m1.wav", "asha_m2.wav"]},
     {"name": "ben",  "enroll": "ben_enroll.wav",  "clips": ["ben_m1.wav"]}
  ]}

  python -m scripts.calibrate_threshold manifest.json --out report.json --max-harmful-rate 0.01

Trials:
  * closed-set: each clip scored against every enrolment (right answer = that person's name);
  * open-set  : each person's clips scored with THEIR OWN enrolment removed (right answer = leave unnamed). This is
                the situation of a guest who did not provide a sample: naming them would be a false accept.
Reported per (threshold, margin): correct / WRONG name / unmatched / false accepts, and the best setting whose
harmful rate (wrong name + false accept) stays within budget.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from app.core.config import get_settings
from app.domain.calibration import summarize
from app.domain.evaluation import IdTrial, evaluate_identification, pick_operating_point, sweep
from app.domain.speakers import cosine_matrix
from app.infra import media
from app.infra.ml.registry import ModelRegistry


def build_trials(people: list[dict], embed) -> tuple[list[IdTrial], list[float], list[float]]:
    enroll = {p["name"]: embed(p["enroll"]) for p in people}
    names = list(enroll)
    trials: list[IdTrial] = []
    genuine: list[float] = []
    impostor: list[float] = []
    for p in people:
        for clip in p["clips"]:
            v = embed(clip)
            sims = cosine_matrix(v[None, :], np.stack([enroll[n] for n in names]))[0]
            scores = dict(zip(names, map(float, sims), strict=True))
            trials.append(IdTrial(p["name"], scores))                                     # closed-set
            trials.append(IdTrial(None, {n: s for n, s in scores.items() if n != p["name"]}))  # open-set
            for n, s in scores.items():
                (genuine if n == p["name"] else impostor).append(s)
    return trials, genuine, impostor


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--out", type=Path, default=Path("calibration_report.json"))
    ap.add_argument("--max-harmful-rate", type=float, default=0.01)
    ap.add_argument("--thresholds", default="0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.70")
    ap.add_argument("--margins", default="0,0.02,0.05,0.08,0.12")
    args = ap.parse_args()

    cfg = get_settings()
    base = args.manifest.parent
    people = json.loads(args.manifest.read_text())["people"]
    if len(people) < 3:
        raise SystemExit("Need at least 3 people to measure impostor scores (8+ recommended)")
    emb = ModelRegistry(cfg).embedder()
    cache: dict[str, np.ndarray] = {}

    def embed(rel: str) -> np.ndarray:
        if rel not in cache:
            path = base / rel
            cache[rel] = emb.embed_crop(path, 0.0, min(media.wav_duration(path), 45.0))
        return cache[rel]

    trials, genuine, impostor = build_trials(people, embed)
    grid = sweep(trials, [float(x) for x in args.thresholds.split(",")], [float(x) for x in args.margins.split(",")])
    best = pick_operating_point(grid, args.max_harmful_rate)
    current = evaluate_identification(trials, cfg.match_threshold, cfg.match_margin)

    report = {
        "embedding_model": cfg.embedding_id, "people": len(people), "trials": len(trials),
        "current_setting": current.as_dict(),
        "recommended": best.as_dict() if best else None,
        "verdict": ("current setting is within the harm budget" if current.harmful_rate <= args.max_harmful_rate
                    else f"CURRENT SETTING IS NOT SAFE: {current.harmful_rate:.1%} of trials end with a wrong or false name"),
        "score_distributions": summarize(genuine, impostor),
        "grid": [r.as_dict() for r in grid],
    }
    args.out.write_text(json.dumps(report, indent=2))
    print(f"embedding model     : {cfg.embedding_id}\ntrials              : {len(trials)} ({len(people)} people)")
    print(f"current threshold/margin {cfg.match_threshold}/{cfg.match_margin}: {report['verdict']}")
    print(f"  enrolled speakers' clips ({current.enrolled_trials}): named correctly {current.correct_rate:.1%}, "
          f"WRONG name {current.wrong_rate:.1%}, left unnamed {current.unmatched_rate:.1%}")
    print(f"  guest clips, nobody enrolled ({current.guest_trials}): wrongly given a name {current.false_accept_rate:.1%}")
    if best:
        print(f"RECOMMENDED: MATCH_THRESHOLD={best.threshold} MATCH_MARGIN={best.margin}  "
              f"(enrolled named correctly {best.correct_rate:.1%}, wrong {best.wrong_rate:.1%}, "
              f"guests wrongly named {best.false_accept_rate:.1%}, harmful overall {best.harmful_rate:.1%})")
    else:
        print("NO SETTING IS SAFE ENOUGH for this budget: the embeddings cannot separate your speakers. "
              "Get better enrolment clips, a stronger embedding model, or disable automatic naming.")
    print(f"full grid written to {args.out}")
    return 0 if best else 2


if __name__ == "__main__":
    raise SystemExit(main())
