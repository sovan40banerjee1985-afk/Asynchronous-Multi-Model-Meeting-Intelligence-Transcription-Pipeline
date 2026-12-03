# Evaluation harness

Reliability is not accuracy: a backend can recover from every crash and still credit a decision to the wrong person.
These tools measure the three AI components against **human-verified** data.

| Component | Tool | Data you provide | Headline numbers |
|---|---|---|---|
| Minutes | `python -m scripts.evaluate_minutes` | `eval/cases/*.json` + transcripts (3 included) | decision/action-item F1, **hallucinated decisions**, **trap hits**, **invented deadlines**, missing action items |
| Speaker naming | `python -m scripts.calibrate_threshold` | single-speaker clips + enrolment clips | correct / **wrong** / unmatched, false accepts on non-enrolled people, best threshold & margin |
| Diarization | `python -m scripts.evaluate_diarization` | audio + RTTM reference | DER = missed + false alarm + confusion |

## Minutes cases

Each case is a transcript (the same `[mm:ss-mm:ss] Speaker: text` format the pipeline produces) plus a gold JSON:

* `decisions`: only what the group actually decided. A proposal, a lean, or a decision that was later **reversed** is *not* a decision.
* `action_items`: `action`, `owner`, `deadline` (`"Not stated"` when nobody gave one).
* `traps`: things that were discussed/proposed/reversed but **not** decided. A model that reports one as a decision has hallucinated.

The three included cases target the known failure modes: a proposal that must not become a decision (`01`), a decision
reversed mid-meeting (`02`), and a discussion where nothing is decided and the model is tempted to invent action items (`03`).
**Add your own from real meetings (with consent)**; 15-30 cases give meaningful numbers, 3 is a smoke test.

```bash
# run the real model (GPU) over the cases and score it, failing if quality gates are missed
python -m scripts.evaluate_minutes --cases eval/cases --out eval/report.json \
    --max-hallucinated-decisions 0 --max-invented-deadlines 0 --max-hallucinated-actions 0 \
    --min-decision-f1 0.8 --min-action-f1 0.7

# or score minutes you already have (no GPU): eval/predictions/<case id>.json = {"minutes": {...}, "attendees": [...]}
python -m scripts.evaluate_minutes --cases eval/cases --predictions eval/predictions
```

## Speaker naming

Manifest: one entry per person with an `enroll` clip and several `clips` of that person speaking alone, recorded in
realistic conditions (not the enrolment session). Use 8+ people. The script scores every clip against every enrolment, and
also runs **open-set** trials (each person's clips with their own enrolment removed: the right answer is "unnamed").
It prints a threshold x margin grid and the best setting whose **harmful rate** (wrong name + false accept) stays under a budget.

## Diarization

Manifest: `[{"audio": "m1.wav", "rttm": "m1.rttm", "num_speakers": 3}]`. DER is reported with and without the standard 0.25 s collar.
