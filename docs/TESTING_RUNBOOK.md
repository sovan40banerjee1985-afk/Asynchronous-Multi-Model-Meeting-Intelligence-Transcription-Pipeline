# Pre-deployment testing runbook

Seven checks, in the order that wastes the least time. Record each result in `docs/EVIDENCE.md` (section 3) as you go.
Do not paste numbers you did not measure; if you lack data for 6 and 7, say so there.

| # | Check | Needs | Time |
|---|---|---|---|
| 1 | `make check` | Linux/WSL, Python 3.12, `ffmpeg`, `util-linux` (`prlimit`), Node 20 | minutes |
| 2 | Docker end-to-end smoke test | Docker, `HF_TOKEN`, a real 30-120 s speech recording | 10-30 min on CPU |
| 3 | Worker crash recovery | the stack from #2 | ~10 min |
| 4 | `make eval-minutes` | the production LLM (GPU or a lot of patience), `HF_TOKEN` | minutes (GPU) |
| 5 | `make eval-selftest` | nothing (it is part of #1) | seconds |
| 6 | Speaker calibration | 8+ people, consented recordings | an afternoon |
| 7 | Diarization evaluation | 2-5 annotated meetings (RTTM) | an afternoon |

---

## 1. `make check`

```bash
python3.12 -m venv .venv && . .venv/bin/activate
sudo apt-get install -y ffmpeg util-linux          # ffprobe + prlimit; macOS lacks prlimit: use Linux/WSL
pip install -r requirements-dev.txt
make format        # FIRST RUN ONLY. Review the diff, commit it on its own as "style: ruff format"
make check         # ruff + format check + mypy + pytest + node tests
```

**Expect the first run to need iteration. That is normal, not a sign the app is broken.** The code was never run through
ruff or mypy before this point.

* **Formatting/lint**: `make format` auto-fixes most of it (import order, quoting, line wrapping, unused `noqa`).
  What remains is real findings to read. Typical: `B904` (add `from e`), `SIM*` simplifications, `S*` security hints.
* **mypy (strict)**: expect findings, e.g. unused `# type: ignore` comments (there are 21 in the code), missing annotations
  on small helpers, `Any` leaking from SQLAlchemy/Celery. Fix them, or loosen one specific module in `pyproject.toml`
  with a comment saying why. Do not switch strict off globally to get a green tick.
* If you want help: paste the first 40 lines of `ruff check .` and `mypy app` output and fix them in batches.

### Getting the skipped tests running

Run `make skips` (it is `pytest -rs`); each skipped test prints its reason. There are only a few possible reasons:

| Skip reason | Fix |
|---|---|
| `ffmpeg/ffprobe not installed` (`test_media.py` and 19 tests in `test_api_flow.py`) | `sudo apt-get install ffmpeg` (pip cannot provide it) |
| `could not import 'fakeredis'/'sqlalchemy'/'alembic'/'fastapi'/'celery'/'bcrypt'/'pydantic_settings'/'starlette'` | `pip install -r requirements-dev.txt` into the *same* venv pytest uses (`which pytest` should be inside `.venv`) |
| `could not import 'jwt'` | `pip install PyJWT` (it is in `requirements-api.txt`) |

Target: **0 skipped**. If something still skips, the reason line says which dependency is missing.
(In the build sandbox the only skips were these dependency/ffmpeg ones; no test is skipped for any other reason.)

---

## 2. Docker end-to-end smoke test

```bash
export HF_TOKEN=hf_xxx            # accept the pyannote model licences with this account first
make e2e-up                       # builds the images (large: torch) and starts postgres, redis, api, worker, maintenance, beat
docker compose -f deploy/docker-compose.e2e.yml logs -f worker     # wait for "worker ready" (models preload; minutes on first run)
AUDIO=path/to/meeting.wav make e2e-smoke
```

Use real speech of 30-120 s. Silence or music will legitimately fail with "No speech was detected".

**Pass** = `16/16 steps passed` (liveness, readiness, auth, upload 202, **duplicate upload returns the same job**, one job
exists, processing done, minutes + transcript + quality present, downloads, **other organisation gets 404**, event stream,
delete 204, data gone 410).

If a step fails, the failing step name tells you where to look:

| Failing step | First place to look |
|---|---|
| `readiness /readyz` | `docker compose ... logs api` (database/Redis reachable? did `migrate` finish?) |
| `upload accepted` | api logs; response body printed by the script (415 = media validation, 422 = consent/form) |
| `processing finished successfully` | `logs worker`: Gemini key/model access, HF token/licence for speaker models, model download, CUDA/CPU errors; the job's `error_message` is printed |
| `minutes are present` | worker log: "minutes failed validation": inspect the job's safe error message and verify `GEMINI_API_KEY` / `GEMINI_MODEL` |
| `another organisation cannot see the job` | **a real isolation bug: stop and investigate before anything else** |

The e2e stack uses small CPU models: it proves the **plumbing**, not quality. Quality is #4, #6 and #7.

Tear down: `make e2e-down` (also deletes the volumes).

---

## 3. Worker crash recovery

Goal: a worker dying mid-job never loses the job. The smoke test is the completion check, so you do not have to poll by hand.

```bash
export E2E_STALE=60               # treat a worker as dead after 60 s without heartbeat (heartbeat is every 20 s). Default 300.
make e2e-up                       # (re)create the stack so the variable takes effect
```

**Terminal A**: `AUDIO=meeting.wav make e2e-smoke`. It prints the live stage (`running transcribe 35% ...`).

**Terminal B**, as soon as A shows `running`:

```bash
C="docker compose -f deploy/docker-compose.e2e.yml"
$C kill -s KILL worker            # a REAL crash: no cleanup, no goodbye
$C exec postgres psql -U mom -c "select left(id,8) id, status, attempts, worker_id, now()-heartbeat_at as silent_for from jobs"
```

You should observe, in this order:

1. status stays `running`, `silent_for` keeps growing (nobody is heart-beating).
2. After `E2E_STALE` seconds plus up to 60 s (the sweep period), `$C logs maintenance` shows **`recovery sweep acted`** and the
   row flips to `queued` with `error_message = "Worker stopped responding; retrying"`. `attempts` is still 1.
3. Start the worker again: `$C up -d worker`. (Order does not matter: recovery is done by the sweeper, not by the restart.
   The original broker message stays invisible until the visibility timeout, which is why the sweeper sends a fresh one.)
4. After the models preload, the worker claims it: `attempts = 2`, status `running`, then `done`.
5. **Terminal A finishes `16/16`**: the job survived the crash.

### Retry limit

Repeat the kill during each of the 3 attempts (`JOB_MAX_ATTEMPTS` defaults to 3). After the third crash the sweeper
must **fail** the job instead of looping:

* status `error`, `error_message` contains "stopped responding repeatedly", `attempts = 3` (never more),
* the media is gone: `$C exec api ls /data/jobs` no longer lists the job id,
* Terminal A fails at "processing finished successfully". That is the expected outcome of this variant.

### Graceful variant (report what you observe)

`$C stop worker` during **transcribe** sends SIGTERM. The design intends: the job returns to `queued` within seconds,
`attempts` is *not* consumed, an event "Retrying..." is published. During **diarize** the stage cannot be interrupted,
so after the 2-minute grace period Docker sends SIGKILL and it behaves like the crash above. This is the least certain
behaviour (Celery's solo pool plus signals): if it does not match, note what happened rather than assuming.

---

## 4. `make eval-minutes`

```bash
export HF_TOKEN=hf_xxx
make eval-minutes                 # runs the production minutes writer on eval/cases and applies the gates
```

Gates: 0 hallucinated decisions, 0 invented deadlines, **0 hallucinated action items**, decision F1 >= 0.8, action F1 >= 0.7.
(The hallucinated-action-items gate is there because case 03 is a meeting where *nothing* was agreed; without it a model
could invent an action item and still pass on pooled F1.)

**Read the printed items before concluding anything.** The scorer matches statements by word overlap (F1 >= 0.5), so a
correct but heavily reworded decision can show as one "MISSED decision" plus one "hallucinated decision". If the two
printed sentences mean the same thing, the *gold wording* needs another phrasing, not the model.

* With three cases there are only two gold decisions, so decision F1 moves in large steps (one miss = 0.67). This is a
  smoke test. For numbers worth quoting, add 15-30 real, consented meetings as cases.
* **Do not loosen the gates to get a pass.** A failure here is the information you wanted.
* Report: `eval/report.json` plus the `aggregate` block.

---

## 5. `make eval-selftest`

Part of #1; runnable alone and instant. It proves the *scorer* rejects bad minutes (reversed decision, proposal promoted to
decision, invented deadline, invented action item) and that the CLI exits non-zero on a failed gate.

---

## 6. Speaker calibration (needs your recordings)

Collect, for **8 or more** people who agreed to it: one enrolment clip each (10-60 s, only them speaking) and 3+ clips each
from **different, realistic meetings** (not the enrolment session; same kind of microphones/rooms you will deploy with).
Convert to 16 kHz mono WAV. Write `manifest.json` (format in `scripts/calibrate_threshold.py` and `eval/README.md`), then:

```bash
python -m scripts.calibrate_threshold manifest.json --out calibration.json --max-harmful-rate 0.01
```

Read it in this order:

1. **"guest clips ... wrongly given a name"**: the number that answers "does it name a guest as a registered person?"
   (each person's clips are re-scored with their own enrolment removed). Anything above your budget at the current
   `MATCH_THRESHOLD` means 0.35 is not safe for your audio.
2. **"enrolled speakers' clips ... WRONG name"**: someone's words credited to the wrong colleague.
3. `RECOMMENDED: MATCH_THRESHOLD=... MATCH_MARGIN=...`: the setting with the fewest harmful errors within budget.
   **"NO SETTING IS SAFE ENOUGH"** (exit 2) means your embeddings cannot separate your speakers: get better enrolment
   clips or a stronger embedding model, or turn automatic naming off. That is a valid, useful result.

If you have no labelled recordings yet, leave this open in `EVIDENCE.md`. Until it is done, treat automatic speaker
naming as **unvalidated**, and keep `MATCH_THRESHOLD` conservative.

---

## 7. Diarization evaluation (needs annotated recordings)

Annotate who spoke when for 2-5 meetings of 5-10 minutes (any tool that exports RTTM: Audacity labels or ELAN converted,
pyannote's annotation tools, or hand-written; the format is one `SPEAKER <file> 1 <start> <duration> <NA> <NA> <speaker> <NA> <NA>`
line per turn). Manifest: `[{"audio": "m1.wav", "rttm": "m1.rttm", "num_speakers": 3}]`.

```bash
python -m scripts.evaluate_diarization manifest.json --out der.json --max-der 0.20
```

Report **pooled DER** both without a collar and with the conventional 0.25 s collar, and look at `speakers_ref -> speakers_hyp`
per file: a collapsed or split speaker count explains most of a bad DER. Exit status 1 means the pooled DER is above
`--max-der`.

---

## What was already verified without any of this

See `docs/EVIDENCE.md` section 1: the domain logic, the media sandbox, the concurrency design (with the race demonstrated
and then fixed), SSE reconnection, content-bound idempotency, the scorer, and a dry run of the three evaluation scripts
with fake models and synthetic data (now `tests/test_eval_scripts.py`). Those prove the *tooling* works. They do not
replace #2-#7, which measure the real stack and the real models on real audio.
