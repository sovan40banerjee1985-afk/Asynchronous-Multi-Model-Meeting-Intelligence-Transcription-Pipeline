# Evidence

What is verified, how to reproduce it, and what you still have to run yourself. Nothing here is estimated: where a number
is not known, the cell says so.

## 1. Verified in the build environment (no network, no GPU, no web framework installed)

| Claim | How it was verified | Reproduce |
|---|---|---|
| Domain logic is correct (overlap, speaker matching with rejection margin, transcript, chunking, minutes validation, faithfulness, calibration, evaluation metrics, state machine, admission, idempotency, proxy trust) | 159 tests in the build sandbox (6 further test modules skip there for missing packages); domain tests were also **mutation-checked** (deliberately broken code makes them fail) | `pytest -q` |
| The ffmpeg sandbox rejects renamed files, HLS/concat playlist tricks, no-audio files and over-long media; kills runaway process groups; scrubs the environment; enforces CPU limits | Tests against the **real** `ffmpeg`/`ffprobe`/`prlimit` | `pytest tests/test_media.py` |
| The request-size limiter cannot be bypassed by omitting or lying about `Content-Length` | Hand-driven ASGI harness | `pytest tests/test_bodylimit.py` |
| **The capacity race is real, and the admission gate fixes it** | 12 threads: unguarded check-then-insert admits **12 of a queue of 3**; gated version admits **exactly 3**, every time (stable over 6 consecutive runs) | `pytest tests/test_db_concurrency_raw.py` |
| Quota, per-user limit and idempotency are exact under concurrency; completion/cancel/error races have exactly one winner; duplicate delivery claims once | Same file (real threads, real SQLite, same SQL shapes as the repository, real `decide()` and state machine) | same |
| SSE: reconnect with `Last-Event-ID` loses and repeats nothing; Redis outage degrades to DB snapshots; terminal event published once; no event lost between reads | 16 tests of the real `events.py` against an in-memory Redis stand-in; the "between reads" test was mutation-checked | `pytest tests/test_redis_services.py` (uses `fakeredis`) |
| The idempotency fingerprint is bound to file **content**: same key + same file name + same size + different bytes is not a replay; hashing rewinds the upload so saving still writes every byte; the digest of what is written is compared with the one the key was bound to | Unit tests of the fingerprint; `hash_upload`/`save_upload` run for real (the rewind test was mutation-checked). The HTTP-level version is in `test_api_flow.py` (section 2) | `pytest tests/test_admission.py tests/test_upload_hash.py` |
| Browser SSE parser and upload-retry logic | Node: split multibyte chunks, keepalives; retries only 0/503/409-in-progress with the **same** key, gives up after 4 attempts | `make test-js` |
| The three evaluation CLIs run end to end and gate by exit code, with **fake models and synthetic data**: speaker calibration (separable data gets a recommendation and exit 0; unseparable data is refused with exit 2), diarization (DER gate flips 0/1), and the minutes *generate* path through the real `MinutesWriter` (reversed decision and invented action item both fail the gates). This proves the tooling, not model quality | `tests/test_eval_scripts.py` | `pytest tests/test_eval_scripts.py` |
| Calibration rates use the right denominators (a perfect system reports 100% correct on enrolled speakers, not 50% because half the trials are guests): found by the test above, fixed, regression-tested | `tests/test_evaluation.py` | same |
| The minutes scorer rejects hallucinated minutes and its CLI gates a release by exit code | `tests/test_evaluate_cli.py` runs the real command | `make eval-selftest` |
| The smoke test detects broken idempotency and broken tenant isolation | Run against a healthy fake API (16/16) and a deliberately broken one (13/16, exit 1) | `scripts/smoke_test.py` |
| YAML/JSON deployment files parse; Compose `depends_on` references exist | PyYAML + checks | `make check` |

## 2. Written but NOT executed here (run these; they are in CI)

`tests/test_api_flow.py`, `tests/test_concurrency.py`, `tests/test_recovery.py`, `tests/test_migrations.py` (need
FastAPI, SQLAlchemy, Alembic, Celery, fakeredis), plus `ruff` and `mypy`. They cover the same behaviours as section 1
through the real services (tenant isolation, consent, hostile uploads, idempotent retries over HTTP, broker failure after
commit, crash-recovery loops that must stop at `JOB_MAX_ATTEMPTS`, forwarded-header spoofing).

```bash
pip install -r requirements-api.txt pytest httpx fakeredis ruff mypy types-redis
make check
```
Result on your machine: `<paste the summary line here>`

## 3. Needs your data and hardware (cannot be produced without them)

| Measurement | Command | Your result |
|---|---|---|
| Minutes quality on the gold cases with the production LLM | `make eval-minutes` | hallucinated decisions: `?`, invented deadlines: `?`, decision F1: `?`, action-item F1: `?` |
| Speaker-naming safety on your recordings | `python -m scripts.calibrate_threshold manifest.json` | recommended threshold/margin: `?`; harmful rate at the current setting: `?` |
| Diarization error rate on annotated meetings | `python -m scripts.evaluate_diarization manifest.json` | pooled DER: `?` (with 0.25 s collar: `?`) |
| Full pipeline on a real recording (Docker, CPU or GPU) | `make e2e-up && AUDIO=speech.wav make e2e-smoke` (see `docs/TESTING_RUNBOOK.md`) | steps passed: `?/16` |
| Worker killed mid-job, then recovered | step-by-step drill in `docs/TESTING_RUNBOOK.md` section 3 (set `E2E_STALE=60`; SIGKILL the worker; watch `queued`, `attempts`, completion; then exhaust the retry limit) | observed: `?` |

Three included gold cases are a smoke test, not a benchmark. Report numbers on 15-30 real (consented) meetings.
