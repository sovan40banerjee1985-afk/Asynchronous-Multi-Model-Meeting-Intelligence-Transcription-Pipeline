# Meeting Minutes (v2)

Upload a meeting recording → get a speaker-labelled transcript and structured minutes
(summary, attendees, discussion points, decisions, action items).

v2 turns the single-process prototype into a multi-tenant service: durable jobs, authentication,
hardened media handling, encrypted storage, observability and a sturdier AI pipeline.

```
 Browser ──HTTPS──▶ Caddy ──▶ API (FastAPI)  ──▶ PostgreSQL   (jobs, users, audit; content encrypted)
                               │   │  ▲
                               │   │  └── Redis Streams (progress events → SSE, resumable)
                               │   └────▶ Redis queue ──▶ GPU worker (Celery, 1 job at a time)
                               │                             ffmpeg → diarize → ASR → voice match → LLM
                               └──────── Celery beat ──▶ maintenance worker (recovery, retention purge)
 Prometheus ◀── API :8000/metrics, worker :9101 ──▶ Grafana, Alertmanager.  Sentry + OpenTelemetry optional.
```

## Demo

This repository is demonstrated locally; no public deployment is required.

- **Recorded walkthrough:** _Add your demo video link here._
- **Screenshots:** add images under `docs/screenshots/` and link them here.
  - `upload.png` — recording upload
  - `processing.png` — job progress
  - `transcript.png` — speaker-labelled transcript
  - `minutes.png` — generated meeting minutes

The video should show the complete flow: sign in, upload a short recording, follow job progress, and inspect the transcript and structured minutes. Use a sample recording that you have permission to share.

## Example output

The following is an illustrative shape of the generated result, not a benchmark or a claim about a particular recording. Replace it with a real, anonymised result from your demo when available.

```json
{
  "summary": "The team agreed to prepare the next release candidate.",
  "attendees": ["Speaker 1", "Speaker 2"],
  "discussion_points": [
    "Release readiness",
    "Outstanding testing work"
  ],
  "decisions": [
    "Run the regression suite before release"
  ],
  "action_items": [
    {
      "task": "Complete regression testing",
      "owner": "Speaker 2",
      "deadline": null
    }
  ]
}
```

## Request lifecycle

```text
Browser
  │ upload recording
  ▼
FastAPI ── validate/authenticate ── persist job and media metadata
  │
  ▼
PostgreSQL job state ── enqueue task ── Redis/Celery
                                      │
                                      ▼
                               Worker claims job
                                      │
                 ffmpeg → diarization → ASR → voice matching → LLM
                                      │
                                      ▼
                         persist transcript and minutes
                                      │
                    Redis Streams → SSE progress updates
                                      │
                                      ▼
                              Browser shows result
```

## What was added, and where

| # | Requirement | Implementation |
|---|---|---|
| 1 | **Persistent jobs** | PostgreSQL + Alembic (`app/db/`, `alembic/`). Redis queue + Celery (`app/worker/`). Atomic `queued→running` **claim**, worker **heartbeat thread**, **crash recovery sweeper** (`services/recovery.py`), **retries with exponential backoff**, terminal failure handling (error state, media purged, transcript kept). **Every status change is a guarded UPDATE derived from one state machine** (`domain/state_machine.py`), so racing writers cannot produce contradictory states. |
| 2 | **Auth** | Register/login, bcrypt, JWT (`core/security.py`, `services/auth.py`). Job ownership + **tenant isolation enforced in one place** (`JobRepository.get_scoped/list_scoped`; cross-tenant access returns 404). Roles `admin`/`member`. Redis **rate limiting** per IP (IPv6 by /64), per account and per user. **Client IP is taken from `X-Forwarded-For` only when the TCP peer is a configured trusted proxy** (`core/proxy.py`). |
| 3 | **Secure file processing** | `infra/media.py`: extension allow-list with the **demuxer forced** from the extension, `-protocol_whitelist file`, **ffprobe validation** (audio stream required, duration/stream sanity), max duration and sample duration, **aggregate upload cap enforced on bytes received** (`core/bodylimit.py`) plus per-file and daily quotas, **sandboxed execution** (no stdin, scrubbed environment, own process group killed on timeout, `prlimit` CPU/memory/output-size limits, optional `bwrap` wrapper), partial-file cleanup on every failure path. |
| 4 | **Privacy** | Transcript/minutes/speaker names **encrypted at rest** with key rotation (`core/crypto.py`). HTTPS via Caddy + HSTS. **Explicit consent** (recording + voice samples) stored with time and IP. **Per-tenant retention** + scheduled **secure deletion** (overwrite + unlink, DB content nulled, tombstone row kept). **Audit log** of logins, result views, downloads, deletes and admin actions. |
| 5 | **Worker architecture** | Separate worker processes (no daemon threads). **Bounded queue** (`MAX_QUEUE_DEPTH`, per-user active jobs). One shared queue via Redis (not per-process). **Cancellation** (instant if queued; cooperative if running, checked per LLM token). **Graceful shutdown**: SIGTERM puts the running job back on the queue without consuming a retry. Crash recovery as in #1. |
| 6 | **Observability** | JSON logs with request/job ids, Prometheus metrics, Grafana dashboard, OpenTelemetry (optional), Sentry (optional, PII-scrubbed), Alertmanager + alert rules. Tracked: job time, GPU memory, queue length, failed %, transcription latency (real-time factor), LLM latency, API latency. See `deploy/`. |
| 7 | **SSE** | Redis Streams: bounded (`MAXLEN`+TTL), ordered (stream id = SSE `id`), **`Last-Event-ID` resume**, DB snapshot when events were trimmed, heartbeats, idle + max-lifetime timeouts (`services/events.py`). |
| 8 | **AI pipeline** | See below. |
| 9 | **Code quality** | Pydantic schemas, dependency injection (`api/deps.py`), centralised error handling (`core/errors.py`), Ruff + mypy (strict) + pre-commit, Alembic, layered architecture, tests. |

### AI pipeline changes

* **Speaker identification** – cosine matching with a **threshold and a margin**: a match is rejected when it is below the threshold *or* too close to the runner-up (from either side: this speaker vs. other names, and this name vs. other speakers). Wrong names are worse than `SPEAKER_01`. Every decision is stored with its score, margin and reason.
* **Overlapping speech** – overlap regions are computed from the diarization (`domain/overlap.py`); they are **excluded from voice embeddings**, and transcript segments that are mostly overlapped are flagged `[overlapping speech]` for the LLM and the reader. (ASR cannot separate two simultaneous voices; flagging is the honest handling.)
* **Transcription** – switched from the Hugging Face pipeline to **faster-whisper**: word-level timestamps **and per-word probabilities**. Low-confidence segments are flagged; silence hallucinations are dropped; run-level confidence stats are stored in `quality`.
* **Structured LLM output** – the model returns JSON that is **validated** (`domain/minutes.py`), with one automatic repair attempt that shows the model its exact error; markdown is rendered deterministically. Attendees come from the diarization, not from the LLM.
* **Faithfulness check** – every discussion point/decision/action item is scored for lexical grounding in the transcript; invented numbers are flagged; owners and deadlines that never appear in the transcript are reset to "Not stated". Notes appear in the minutes ("Verification notes"). **This is a heuristic, not entailment** – it catches common small-model inventions, it does not prove claims true.
* **Long recordings** – chunking at speaker-turn boundaries with **overlapping context**, a rolling tail of earlier notes, and hierarchical merging when notes are still too long (`worker/minutes_writer.py`, `domain/chunking.py`).
* **Model management** – model ids and revisions are configurable and **recorded on every job**; models load lazily with an LLM **self-test** at start-up; worker health (loaded models, GPU memory, versions) is published to Redis and `/api/health/workers`.
* **Memory** – the pipeline passes file *paths* to pyannote/faster-whisper, embeds only the needed excerpts, and deletes original uploads as soon as audio is extracted.

### v2.1 hardening (from an external review)

| Finding | Fix | Where | Proof |
|---|---|---|---|
| **Quota bypass**: a request without `Content-Length` reserved 0 bytes; concurrent uploads were invisible | Reserve the declared size, or the **worst case** (max request size) when absent; reservations count against the quota while uploading; the quota is **re-checked on the actual bytes** at finalize | `JobService.reserve/finalize`, `domain/admission.py` | `test_db_concurrency_raw.py`, `test_concurrency.py`, `test_api_flow.py` |
| **Forwarded-IP spoofing** (and uvicorn was started with `--forwarded-allow-ips "*"`) | `TRUSTED_PROXIES`; right-most-untrusted algorithm; uvicorn runs with `--no-proxy-headers`; Caddy **overwrites** `X-Forwarded-*`; HTTPS redirect also needs a trusted peer | `core/proxy.py`, `deploy/` | `test_proxy.py` (spoofing, prepended lies, garbage chains) |
| **Dispatch failure deleted committed jobs** | After the commit a job is **never deleted**; an unconfirmed publish leaves it `queued` and the sweeper re-sends it (grace period, retried every sweep). Duplicate delivery is harmless (atomic claim) | `JobService._dispatch`, `services/recovery.py` | `test_concurrency.py`, `test_recovery.py`, `test_api_flow.py` |
| **Capacity race** (check-then-insert) | **Admission gate**: one row whose lock serialises count + insert, for the queue depth, the per-user limit and the quota; portable to PostgreSQL and SQLite | `AdmissionGate`, `JobRepository.acquire_admission_lock` | `test_db_concurrency_raw.py` first *demonstrates the race* (12 admitted into a queue of 3), then shows the gate holds exactly |
| **Duplicate jobs on client retry** | `Idempotency-Key` header: stored per user with a unique index and a request fingerprint that covers the form fields **and the SHA-256 of every uploaded file** (computed by the server from the received bytes, before the replay check, and re-verified against the bytes written to disk). Replay returns the original job (HTTP 200, `Idempotent-Replay: true`); a different request or a different recording under the same key, even with the same file name and size, is rejected (422); an in-flight original gives 409 + `Retry-After`. The web UI sends a key and retries safely | `domain/idempotency.py`, `routes/jobs.py`, `static/app.js` | `test_admission.py`, `test_upload_hash.py`, `test_api_flow.py`, `test_concurrency.py`, Node retry test |
| **Completion vs cancellation** | Guarded transitions from the state machine; `cancel` re-reads and retries if the job moved under it; a finished job can never become cancelled | `domain/state_machine.py` | 25-round thread races in `test_db_concurrency_raw.py` |
| **SSE resilience** | Terminal events published once; **Redis outage degrades to database snapshots** instead of erroring; fixed a gap where an event published between two reads could be missed | `services/events.py` | `test_redis_services.py` (16 tests, incl. the exact reconnect scenario) |

Creating a job over a flaky connection is now safe end to end: the client retries with the same key, the server either
returns the job it already made or continues the interrupted upload, and a queued job survives a broker timeout.

### Measuring AI quality (`eval/`, `scripts/`)

A reliable backend can still credit a decision to the wrong person, so quality is measured against human-verified data:

* **Minutes**: `python -m scripts.evaluate_minutes` scores decisions/action items (precision, recall, F1), **hallucinated decisions**, **non-decisions reported as decisions ("traps")**, **invented deadlines**, wrong owners and **missed action items**, and can fail a release (`--max-hallucinated-decisions 0 ...`). Three hand-written cases ship in `eval/cases` (a proposal that must not become a decision, a decision reversed mid-meeting, a meeting where nothing is decided). Add yours; 15-30 cases give meaningful numbers.
* **Speaker naming**: `python -m scripts.calibrate_threshold` scores clips against enrolments, including **open-set** trials (a guest with no sample must stay unnamed), sweeps threshold x margin, and recommends the setting with the fewest *harmful* errors (wrong name + false accept).
* **Diarization**: `python -m scripts.evaluate_diarization` reports **DER** (missed + false alarm + confusion, overlap-aware, optimal speaker mapping, with and without the 0.25 s collar).

Two honest findings while building this: the **faithfulness checker cannot detect a proposal promoted to a decision** (the sentence *is* in the transcript), which is exactly what the gold-based scorer is for; and the first version of the scorer credited a *reversed* decision ("go with Adyen") as the correct one because the two sentences share most words, so known wrong answers now compete in the matching (regression-tested).

> **The 0.35 match threshold is an uncalibrated default.** Run
> `python -m scripts.calibrate_threshold manifest.json` on labelled recordings from *your* environment
> (it reports EER, thresholds for 1 % / 0.1 % false-accept rates and a margin) before relying on speaker naming.

## Run it

### Local development (no GPU needed for the API)

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt          # or requirements-api.txt for API-only work
docker run -d -p 6379:6379 redis:7
cp .env.example .env                         # then set ENV=dev (SQLite + fixed, public dev keys; never use in prod)
alembic upgrade head
uvicorn app.main:create_app --factory --reload
# GPU worker (separate terminal):
celery -A app.worker.celery_app worker -Q mom -P solo -l INFO
# maintenance + beat (separate terminals):
WORKER_ROLE=maintenance celery -A app.worker.celery_app worker -Q maintenance -c 2 -l INFO
celery -A app.worker.celery_app beat -l INFO
```
Open http://localhost:8000, create an organisation, upload a recording. API docs: `/docs` (dev only).
Set `GEMINI_API_KEY` for hosted minutes generation. Set `HF_TOKEN` and accept the Pyannote model licences on Hugging Face for speaker diarization/embedding models that require access.

### Production

```bash
cp .env.example .env     # fill every secret (see comments); ENV=prod refuses weak/default secrets
printf %s "$METRICS_TOKEN" > deploy/metrics_token
docker compose -f deploy/docker-compose.yml --env-file .env up -d --build
docker compose -f deploy/docker-compose.yml exec api python -m scripts.manage create-admin --tenant "Acme" --email you@acme.com
```
Needs an NVIDIA GPU + container toolkit for `worker`. `beat` must run as exactly one instance.
To scale, run more `worker` containers (each takes one job at a time; the DB claim prevents double processing).

## Configuration highlights (`app/core/config.py`, all env vars)

| Variable | Default | Purpose |
|---|---|---|
| `ENV` | `dev` | `prod` enforces strong secrets, PostgreSQL and HTTPS |
| `DATABASE_URL` / `REDIS_URL` | SQLite / localhost | infrastructure |
| `JWT_SECRET`, `DATA_ENCRYPTION_KEYS` | dev values | secrets; keys are comma-separated, first encrypts (rotation) |
| `MAX_UPLOAD_MB` / `MAX_REQUEST_MB` / `DAILY_UPLOAD_QUOTA_MB` | 2048 / 2560 / 20480 | per file / per request / per user per 24 h |
| `MAX_MEDIA_SECONDS` / `MAX_SAMPLE_SECONDS` | 4 h / 180 s | duration limits |
| `MAX_QUEUE_DEPTH`, `MAX_ACTIVE_JOBS_PER_USER` | 20, 2 | bounded queue |
| `JOB_MAX_SECONDS`, `JOB_MAX_ATTEMPTS`, `STALE_JOB_SECONDS` | 3 h, 3, 300 | deadlines, retries, crash detection |
| `DEFAULT_RETENTION_HOURS` | 24 | tenants can override via `PATCH /api/admin/tenant` |
| `MATCH_THRESHOLD`, `MATCH_MARGIN` | 0.35, 0.05 | **calibrate** |
| `WHISPER_MODEL`, `WHISPER_LANGUAGE` | `medium.en`, `en` | use `medium`/`large-v3` for other languages |
| `GEMINI_API_KEY` | empty | required by the worker when minutes generation starts |
| `GEMINI_MODEL` | `gemini-3.8-flash` | Gemini Developer API model for minutes generation |
| `FFMPEG_WRAPPER` | empty | e.g. `bwrap --unshare-all --ro-bind / / --dev /dev --tmpfs /tmp` |
| `TRUSTED_PROXIES` | empty | IPs/CIDRs allowed to set `X-Forwarded-For`; empty = never trusted |
| `UNDISPATCHED_GRACE_SECONDS` | 60 | a queued job never confirmed as published is re-sent after this |

## API

`POST /api/auth/{register,login,refresh}` · `GET /api/auth/me` ·
`POST /api/jobs` (multipart, with consent flags; send an `Idempotency-Key` header) · `GET /api/jobs` · `GET /api/jobs/{id}` ·
`GET /api/jobs/{id}/result` · `GET /api/jobs/{id}/events` (SSE, `Authorization` + `Last-Event-ID`) ·
`POST /api/jobs/{id}/cancel` · `DELETE /api/jobs/{id}` · `GET /api/jobs/{id}/{minutes.md,transcript.txt}` ·
admin: `/api/admin/{users,tenant,audit}` · ops: `/healthz`, `/readyz`, `/api/health/workers`, `/metrics`.
Errors are always `{"error": {"code", "message", "request_id", "details?"}}`.

## Operations

* **Key rotation**: prepend a new key to `DATA_ENCRYPTION_KEYS` (`NEW,OLD`), redeploy, run `python -m scripts.manage rotate-keys`, then drop `OLD`.
* **Retention** runs every `RETENTION_SWEEP_MINUTES`; `python -m scripts.manage purge-now` forces it.
* **Alerts** (`deploy/alerts.yml`): worker down, queue backlog, failure rate, crash recoveries, GPU memory, slow transcription, invalid LLM output, API 5xx/latency. Put a real receiver in `deploy/alertmanager.yml`.
* Grafana (127.0.0.1:3000) is provisioned with a dashboard; expose it only behind SSO or a tunnel.

## Tests and tooling

```bash
make check        # ruff + mypy + pytest (what CI runs)
pytest -q         # domain, crypto, media sandbox (needs ffmpeg), proxy trust, state machine, evaluation, raw-SQL concurrency;
                  # API-flow, concurrency, recovery, Redis and migration tests need the API requirements + fakeredis (they skip otherwise)
make eval-selftest   # the minutes scorer must reject hallucinated minutes (no GPU)
make e2e-up && AUDIO=speech.wav make e2e-smoke   # real stack on CPU; see deploy/docker-compose.e2e.yml
ruff check . && ruff format --check . && mypy app
pre-commit install
```

### What was actually verified while building this

See **[docs/EVIDENCE.md](docs/EVIDENCE.md)**: a claim-by-claim table (what was run, how to reproduce it), the tests that are
written but still need *your* environment (FastAPI/SQLAlchemy/Celery stack, ruff, mypy), and the measurements that need
your recordings and hardware, with blanks for your results rather than invented numbers.

## Selected design decisions

- **Celery for processing:** transcription and summarisation are long-running tasks, so they should not run inside an HTTP request or FastAPI background task.
- **PostgreSQL for durable state:** job status, ownership, audit data and generated results survive API and worker restarts.
- **Redis for queueing and progress:** Celery uses Redis for task dispatch, while Redis Streams supports ordered, resumable SSE progress events.
- **Atomic job claiming and guarded state transitions:** database-side updates protect against workers or API requests racing to change the same job.
- **Conservative speaker naming:** uncertain voice matches remain anonymous rather than assigning a potentially incorrect identity.


The local verification completed during development covered API health/readiness, worker health,
audio upload and processing, transcript/minutes generation, authentication, job retrieval,
speaker registration/matching, cancellation, deletion, retention cleanup, invalid-media rejection,
and persistence across an API restart. The following still need explicit end-to-end verification
before being presented as tested: automatic retry after a real worker failure, cross-tenant
isolation through the API, successful speaker-profile deletion, and duplicate Celery task execution.
See `docs/EVIDENCE.md` for the reproducible evidence and environment-dependent checks.

## Known limitations / trade-offs

* **Uploads are spooled to a temp directory** by the multipart parser before the endpoint runs (the size cap is enforced on bytes at the ASGI layer and at Caddy). For the same reason an idempotent *replay* still receives the whole body, and (only when a key is sent) the server hashes it once before recognising it as a replay.
* The admission gate serialises all job admissions through one row. That is a deliberately tiny critical section (a few indexed queries) and far below the rate limits, but it is a global lock; shard it per tenant if you ever admit thousands of jobs per second. Point `TMPDIR` at a volume sized for `MAX_REQUEST_MB` × concurrent uploads (the Dockerfile sets `/data/tmp`).
* **Media is not application-encrypted** (ffmpeg needs plaintext). It is short-lived and securely deleted, but use an **encrypted volume** for `/data`. Overwrite-then-delete is not a guarantee on SSDs/CoW filesystems/snapshots; volume encryption is.
* The **solo pool** (one job at a time, no CUDA-after-fork issues) has no pre-emptive hard time limit; the deadline is cooperative, and the heartbeat + sweeper handle truly hung processes.
* JWTs cannot be revoked individually; deactivating a user takes effect immediately because the user row is checked on every request. Sign-out is client-side.
* Rate limiting is fixed-window (bursty at window edges). The faithfulness check is lexical.
* pyannote revision pinning uses the `name@revision` form; verify it with your pyannote version.
* Public registration creates a **new tenant**; members are added by that tenant's admins. The UI has no admin screens (use the API).

## Migrating from v1

Environment: `WHISPER_ID` → `WHISPER_MODEL` (faster-whisper model names), `JOB_TTL_HOURS` → `DEFAULT_RETENTION_HOURS`,
`MAX_UPLOAD_MB` unchanged. Start with `uvicorn app.main:create_app --factory`. All endpoints now require login and the
minutes are structured JSON (markdown is rendered on download). Your original design notes are kept in `docs/notes/`.


## Persistent speaker profiles

MOM can now retain a user's consented speaker voice embeddings between meetings.
The original per-meeting `sample_names` / `sample_files` upload workflow remains
supported and takes precedence over a saved profile with the same name.

### Register a profile

The authenticated user must explicitly confirm consent. Upload a clear voice
sample (at least `MIN_SAMPLE_SECONDS`, at most `MAX_SAMPLE_SECONDS`):

```bash
curl -X POST http://localhost:8000/api/speakers \
  -H "Authorization: Bearer $TOKEN" \
  -F "name=Tanmoy" \
  -F "consent=true" \
  -F "sample=@tanmoy_voice.wav"
```

Register another person the same way, for example `name=Gemini`. Registering
the same name again for the same account replaces that profile's embedding.

### List and delete profiles

```bash
curl http://localhost:8000/api/speakers \
  -H "Authorization: Bearer $TOKEN"

curl -X DELETE http://localhost:8000/api/speakers/PROFILE_ID \
  -H "Authorization: Bearer $TOKEN"
```

### Use saved profiles in a meeting

When creating a meeting, send `voice_sample_consent=true` to explicitly allow
the worker to compare the meeting voices against the current user's saved
profiles. You do not need to attach `sample_names` or `sample_files` again.
If the consent field is false, persistent profiles are not loaded for that job.
Unknown or low-confidence speakers remain anonymous.

Names and embeddings are encrypted at rest using the configured
`DATA_ENCRYPTION_KEYS`. Raw profile audio is written to a restricted temporary
directory and deleted after embedding extraction. Profiles are scoped to both
the authenticated user and tenant. Embeddings are only reused when their
configured embedding-model fingerprint matches the worker's current model.
For reliable production behavior, pin `EMBEDDING_REVISION` rather than using
a moving `latest` model revision.

### Database migration

Apply the new Alembic revision before starting the updated API and worker:

```bash
alembic upgrade head
```

The new revision is `0003_persistent_speaker_profiles`. Existing jobs and
per-meeting voice-sample behavior are unchanged.
