# MOM — Meeting Intelligence and Transcription Pipeline

An asynchronous, multi-tenant service that turns meeting recordings into speaker-labelled transcripts and structured meeting minutes, including summaries, decisions, discussion points, and action items.

## Demo

[Watch the YouTube walkthrough](https://youtu.be/Zxf4cmOG-2k)

## Contents

- [Capabilities](#key-capabilities)
- [Technology](#technology-stack)
- [Architecture](#architecture)
- [Processing workflow](#processing-workflow)
- [Reliability and security](#reliability-and-safety)
- [Performance](#performance-benchmark)
- [Monitoring](#monitoring-and-observability)
- [Repository map](#repository-map)
- [Local setup](#local-setup)
- [Configuration](#configuration)
- [Docker Compose](#run-with-docker-compose)
- [Tests](#tests)
- [Limitations](#known-limitations)

## Key capabilities

- Asynchronous meeting processing with job status, progress events, and resumable SSE updates.
- Word-timestamped transcription, speaker diarization, optional saved speaker profiles, and structured minutes.
- Tenant-scoped authentication and job access.
- Encrypted stored transcript/minutes, consent records, audit events, and configurable retention.
- Checkpointing, retries, crash recovery, bounded admission, cancellation, and graceful worker shutdown.
- Prometheus metrics and provisioned Grafana dashboards.

## Technology stack

| Responsibility | Components |
|---|---|
| API and validation | Python, FastAPI, Pydantic, SQLAlchemy |
| Persistence | PostgreSQL, Alembic |
| Queue and events | Redis, Celery, Redis Streams, SSE |
| Media and ML | FFmpeg/FFprobe, faster-whisper, pyannote.audio, embedding-based speaker matching |
| Minutes generation | Groq adapter by default in the CPU override; Gemini is configurable. Structured output is validated in the application. |
| Operations | Docker Compose, Prometheus, Grafana, Alertmanager; optional OpenTelemetry and Sentry |
| Quality | pytest, Ruff, mypy; Node tests for browser upload/SSE helpers |

## Architecture

```mermaid
flowchart LR
    C[Client / Browser] -->|HTTPS or API| API[FastAPI]
    API --> AUTH[Authentication, tenant scope, validation]
    API -->|job state and encrypted results| PG[(PostgreSQL)]
    API -->|per-job files| FS[(Local data volume)]
    API -->|dispatch and progress events| R[(Redis broker and streams)]
    R --> CW[Celery processing worker]
    R --> MW[Celery maintenance worker]
    CW --> MEDIA[FFmpeg / FFprobe]
    MEDIA --> ASR[faster-whisper ASR]
    MEDIA --> DIA[pyannote speaker diarization]
    ASR --> MATCH[Speaker matching]
    DIA --> MATCH
    MATCH --> LLM[Groq or configured Gemini minutes generation]
    LLM --> PG
    CW --> FS
    API -->|/metrics| PROM[Prometheus]
    CW -->|:9101/metrics| PROM
    PROM --> G[Grafana dashboards]
    PROM --> AM[Alertmanager]
```

The production Compose file also defines Caddy for TLS termination. The local CPU override removes that public-facing Caddy profile and binds the API to loopback. Detailed notes: [architecture](docs/ARCHITECTURE.md), [processing workflow](docs/PROCESSING_WORKFLOW.md).

## Processing workflow

1. The client authenticates and submits a multipart recording request with an idempotency key and explicit recording consent.
2. FastAPI validates identity, metadata, upload limits, media type and request admission; the service stores media in an isolated per-job directory and persists the job.
3. The API dispatches a Celery task through Redis and returns the accepted job identifier.
4. The worker atomically claims the job, runs media validation/extraction and pipeline stages, and publishes progress events to Redis Streams.
5. ASR and diarization run on the recording. Speaker matching can use consented saved profiles. A configured LLM creates structured minutes; the application validates and checks grounding.
6. Transcript and minutes are encrypted and persisted with quality/model metadata. The client polls job state or resumes SSE progress.

Maintenance tasks recover stale jobs and perform retention/orphan cleanup. More detail is in [PROCESSING_WORKFLOW.md](docs/PROCESSING_WORKFLOW.md).

## Reliability and safety

Implemented protections include per-job file isolation, SHA-256 upload integrity/idempotency support, FFprobe stream/duration validation, sandboxed FFmpeg execution, upload and media duration limits, and queue/per-user admission limits. Celery uses late acknowledgement and worker-lost requeue behavior; recovery sweeps stale jobs. Processing supports cooperative cancellation and checkpointing, and warm shutdown returns active work to the queue. Consent for recordings and optional voice samples is recorded. See the implementation in `app/infra/media.py`, `app/services/jobs.py`, `app/domain/admission.py`, `app/worker/`, and `app/core/crypto.py`.

## Authentication and security

The application implements tenant/user registration and login, bcrypt password hashing, JWT access tokens, refresh-token rotation, role-aware administration, scoped job access, and rate limits. Stored transcript/minutes and speaker information use encryption at rest. Proxy headers are trusted only from configured proxies; the API is configured not to accept arbitrary forwarded headers. Production Compose configures Caddy TLS/HSTS. Exact configuration is documented in [.env.example](.env.example); never commit `.env`.

## Performance benchmark

**The reported throughput and latency are from a lightweight public configuration endpoint, `GET /api/auth/config`. They are not AI pipeline throughput, meeting upload performance, or end-to-end processing latency.**

The local benchmark exercised 2,700 requests across request totals of 100, 500, and 1,000 at concurrency 1, 5, and 10. All 2,700 returned success (0% observed errors). The maximum observed stage throughput was 714.69 requests/second; the best P95 was 20.93 ms. These are separate best observations and must not be interpreted as a single run result. One 100-request/concurrency-10 stage showed a large P95 outlier; see raw CSV.

AI stage timings and end-to-end meeting-processing results remain pending because no suitable consented recording was available for the benchmark. No production-scale performance claim follows from this local test. Full methodology and all results: [performance report](reports/performance/REPORT.md), [API CSV](reports/performance/api_results.csv), [resource samples](reports/performance/resource_samples.csv). Run the harness with `.venv/Scripts/python reports/performance/benchmark_api.py` while the local API and Prometheus are available.

## Monitoring and observability

Prometheus scrapes API `/metrics` and worker `:9101/metrics` every 15 seconds. The provisioned Grafana dashboards show API request rates/latencies, job and pipeline histograms/counters, worker heartbeat, process CPU/RSS, and GPU memory where a GPU capacity metric exists. In CPU mode, GPU memory is not a meaningful measurement. Dashboard JSON and scrape configuration are under `deploy/grafana/` and `deploy/prometheus.yml`. The current scrape and dashboard notes are summarized in the [performance report](reports/performance/REPORT.md).

No dashboard screenshots are included. To capture real evidence, run the stack and save a screenshot from the provisioned MOM Performance dashboard under `docs/images/`; include the time range and ensure the panels show live data before linking it here.

## Repository map

```text
app/api/             FastAPI routes and dependencies
app/core/            Settings, security, middleware, metrics, telemetry
app/db/               SQLAlchemy models and repositories
app/domain/           Job state, minutes, transcript and evaluation logic
app/infra/            Redis, media handling, ML adapters and model registry
app/services/         Authentication, jobs, storage, dispatch and recovery
app/worker/           Celery tasks, runner, lifecycle and minutes writer
alembic/              Database migrations
deploy/               Dockerfiles, Compose, Prometheus and Grafana config
docs/                 Evidence and testing/architecture documentation
reports/performance/  Reproducible benchmark script and captured results
tests/                Python and browser-side tests
```

## Local setup

Prerequisites: Python 3.12, Git, FFmpeg/FFprobe for media handling, and (for the full stack) Docker with Compose. Model downloads and hosted LLM generation require network access and applicable credentials.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

For direct local API development, configure a development `.env` using [.env.example](.env.example), ensure PostgreSQL and Redis are running, then:

```powershell
alembic upgrade head
uvicorn app.main:create_app --factory --reload
```

The API health endpoints are `/healthz` (liveness) and `/readyz` (dependency readiness). The direct API command alone does not launch the Celery worker; use Compose for the complete asynchronous stack.

## Configuration

Copy `.env.example` to `.env` and provide local secrets and endpoints as appropriate. Required production values include database credentials, JWT secret, encryption keys, and metrics token. The CPU Compose override defaults to Groq; provide `GROQ_API_KEY` if generating minutes. Hugging Face access may be needed for gated speaker diarization models. Optional monitoring integrations are controlled by `SENTRY_DSN` and `OTEL_EXPORTER_OTLP_ENDPOINT`. Keep secrets out of source control and logs.

## Run with Docker Compose

For local CPU development using the Groq-compatible derived worker image:

```powershell
docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.cpu.yml --env-file .env up -d --build
docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.cpu.yml --env-file .env exec api alembic upgrade head
docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.cpu.yml --env-file .env exec api python -m scripts.manage create-admin --tenant "Local" --email you@example.com
```

The API is bound to `127.0.0.1:8000`; Prometheus and Grafana are loopback-bound on ports 9090 and 3000. Check `http://127.0.0.1:8000/healthz` and `/readyz`. The base Compose production setup runs migrations as a dedicated one-shot service; the local command above explicitly applies migrations for the CPU override. Shut down without deleting volumes:

```powershell
docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.cpu.yml --env-file .env down
```

Avoid `down -v` unless intentionally discarding persistent data. See [LOCAL_SETUP.md](docs/LOCAL_SETUP.md) for operational details.

## Tests

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:ENV='dev'; $env:FORCE_HTTPS='false'
python -m pytest -q
```

The full suite also includes `node tests/js/sse_parser.test.js` and `node tests/js/upload_retry.test.js` for browser-side helpers. `make check` runs Ruff, mypy, pytest, and those Node tests where Make and the tools are installed. See [TESTING_RUNBOOK.md](docs/TESTING_RUNBOOK.md).

## Known limitations

- The benchmark covers a public lightweight endpoint only; AI end-to-end and stage timing remain pending a suitable consented recording.
- Speaker matching thresholds require calibration on representative labelled recordings; the repository documents evaluation tooling but does not establish universal accuracy.
- Local CPU inference is resource-intensive and may be slow. Performance depends on model, recording length, host resources, and provider latency.
- Faithfulness checks are heuristic grounding checks, not proof of factual entailment.
- This repository and its local benchmark do not establish production readiness or production-scale capacity.

## License

No license file is present in this repository; no license terms are asserted here.
