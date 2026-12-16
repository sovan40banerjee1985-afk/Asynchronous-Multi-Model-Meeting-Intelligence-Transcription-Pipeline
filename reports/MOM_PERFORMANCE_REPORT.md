# MOM Performance, Load, Pipeline, and Reliability Report

**Run date:** 2026-12-15  
**Verdict:** Production readiness is **not established** by this run. The live API passed a bounded synthetic config-endpoint load check, and all core service and scrape health checks passed. No end-to-end meeting job or AI pipeline execution was performed, so worker throughput, queue wait, transcription/diarization/LLM latency, and output correctness remain unverified.

## 1. System inspected

The running Compose project is `mom`, using `deploy/docker-compose.yml` plus `deploy/docker-compose.cpu.yml`. It includes FastAPI, a CPU worker, maintenance worker, Celery Beat, PostgreSQL, Redis, Prometheus, Alertmanager, and Grafana.

- API: `GET /api/auth/config` is a public, lightweight endpoint returning whether registration is open. It does not require an account and avoids meeting-job or database-heavy work.
- Job submission: `POST /api/jobs` accepts multipart `video`, requires authenticated user and `recording_consent=true` for a valid job, and accepts fields such as title, date, location, and optional speaker count. The endpoint documents an 8–64 character `Idempotency-Key`.
- Celery routes `mom.process_job` to queue `mom`; recovery, purge, and cleanup tasks use `maintenance`. Worker prefetch is 1 and late acknowledgements are enabled.
- No audio fixture suitable for a meeting was found in the repository. The API-flow tests generate a 4-second synthetic sine wave; it contains no meeting speech and is unsuitable for transcription/diarization evaluation.
- `requirements-dev.txt` declares pytest and supporting test dependencies, but pytest is not installed in the host Python or the running API container. No Locust, k6, or hey executable was found. The bounded HTTP test below used Python's standard library only.

### Resource and health snapshot

The Compose CPU override sets `DEVICE=cpu` and `PRELOAD_MODELS=false`; this run did not exercise the production GPU worker. The API and worker have no explicit per-container CPU or memory limit in Docker inspection. The worker has no Docker healthcheck (API, PostgreSQL, and Redis do).

At the resource snapshot after the load check:

- Host: 15.74 GiB visible RAM, 2.41 GiB free.
- Docker-reported API container: 94.86 MiB RAM, 0.18% instantaneous CPU.
- Docker-reported worker container: 117.1 MiB RAM, 0.37% instantaneous CPU.
- Prometheus process metrics over the preceding five minutes: API about 0.00446 CPU cores and 130,117,632 bytes RSS; worker about 0.00253 CPU cores and 126,918,656 bytes RSS. These are process measurements, not system-wide CPU.
- API readiness returned `{"status":"ready"}`; API, PostgreSQL, and Redis were healthy. Both Prometheus targets were UP.
- Celery inspect found two online nodes and no active tasks. Redis `LLEN mom` returned 0.

The 2.41 GiB free host RAM and disabled model preload are material constraints. I did not start a model-backed audio job.

## 2. API baseline and concurrency results

The tested route was `GET /api/auth/config`; health and metrics routes were excluded. The client connected directly to `127.0.0.1`. Each stage used a fixed request count; throughput is total requests divided by total stage wall time, not overlapping request durations. Percentiles use nearest-rank over the individual request latency samples.

| Concurrent clients | Requests | 2xx | Failed | HTTP statuses | Average | P50 | P95 | P99 | Throughput |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 1 | 40 | 40 | 0 | 200: 40 | 6.58 ms | 3.31 ms | 17.49 ms | 26.19 ms | 148.12 req/s |
| 5 | 50 | 50 | 0 | 200: 50 | 8.29 ms | 7.44 ms | 16.78 ms | 29.24 ms | 577.74 req/s |
| 10 | 50 | 50 | 0 | 200: 50 | 14.25 ms | 13.24 ms | 19.90 ms | 23.34 ms | 647.47 req/s |
| 20 | 50 | 50 | 0 | 200: 50 | 26.36 ms | 26.39 ms | 33.21 ms | 37.62 ms | 628.01 req/s |

Readiness passed before and after every stage; no service became unhealthy. This is a short localhost test of a lightweight configuration endpoint, not a sustained-capacity or user-facing workflow benchmark. Throughput flattened between 10 and 20 clients while latency rose, but the sample is too small and the endpoint too lightweight to establish a production bottleneck.

A first attempt used `localhost` and showed roughly 2-second request times. I stopped and discarded those numbers. Direct IPv4 loopback (`127.0.0.1`) produced the results shown; the extra delay on the `localhost` path was not isolated further.

Per-stage container CPU/RAM attribution was not reliable: the initial sampling script had a unit conversion error for memory and sampled Docker CPU too coarsely for the very short stages. I have not represented those values as per-stage measurements. The valid aggregate/process snapshots are listed above.

## 3. End-to-end meeting processing

**Not executed.** No suitable repository meeting audio was available, and no test account was selected or created. I did not submit an upload or use existing user data. The synthetic test sine wave is not a valid substitute for meeting content. With the CPU worker's models not preloaded and only 2.41 GiB of host RAM free, starting model loading would also have been an unsafe and unrepresentative test here.

Consequently, this run has no measured job creation-to-completion time, queue wait, diarization duration, LLM duration, or output-quality result.

## 4. Worker and AI pipeline metrics

Prometheus target API reported `mom-api=UP` and `mom-worker=UP`. The API histogram now contains observations for the benchmark route. The worker was idle during this run.

Live worker metric values at inspection:

- `mom_job_duration_seconds_count = 0`; no successful job duration observation.
- `mom_stage_duration_seconds_count`: no series.
- `mom_jobs_finished_total`: no series.
- `mom_transcription_duration_seconds_count = 0` and transcription real-time factor count = 0.
- `mom_llm_generation_seconds_count`: no series; `mom_llm_tokens_generated_total = 0`.
- `mom_minutes_faithfulness_score_count = 0`.
- GPU used and total gauges both reported 0 bytes; `mom_model_loaded` had no series.
- Worker heartbeat age was about 29 seconds at the sample.

These observations do not establish AI pipeline performance. Since no job was run, most are consistent with an idle worker. GPU zero gauges reflect the CPU development configuration and do not indicate available GPU capacity.

## 5. Reliability checks

- **Executed:** malformed `POST /api/auth/login` body `{}` returned HTTP 422 as expected. This exercised request validation without creating an account or job.
- **Passed after testing:** API readiness remained ready; Postgres and Redis remained healthy; Prometheus targets remained UP; Celery workers remained online and idle.
- **Not executed:** invalid/unsupported media upload, oversized upload, idempotent duplicate submission, controlled retry, and worker-recovery test. These require an authenticated test account and/or safe test audio. I did not create persistent accounts/jobs or interrupt workers. Recovery testing was not done in an isolated environment.
- The database job-count gauge showed 1 job in `error` and 0 in other statuses at the time of query. Its origin was not investigated, and I did not inspect job content.

The existing pytest suite was not run because pytest is unavailable in the host and running API container. No application code changes were made.

## 6. Grafana verification

The existing provisioned dashboard was reachable through Grafana's dashboard API:

- Title: **MOM Performance**
- UID: `mom-performance`
- Folder: **Meeting Minutes**
- Panels: 33 across API Performance, Worker Performance, AI Pipeline, Resources, and Job Monitoring.
- Existing Prometheus datasource UID: `prometheus`.
- All 28 panel PromQL expressions were sent to the live Prometheus query API; none returned a PromQL error.

Panels with no live data at inspection:

- HTTP 5xx rate: no 5xx observations.
- Job duration percentiles: zero successful job observations.
- Pipeline stage percentiles: no stage series.
- Completed/failed jobs per minute: no finished-job counter series.
- Transcription duration and real-time factor: histogram counts are zero.
- LLM generation duration: no observations.
- Faithfulness score: zero observations.
- GPU memory: no positive GPU capacity in the CPU worker.
- Model-loaded status: no gauge series.

I updated the dashboard PromQL to guard job/transcription/faithfulness quantiles on a positive observation count, and to show GPU memory only when total GPU capacity is positive. This prevents default zero-valued gauges/histograms from appearing as measured zero-duration work or usable GPU memory. The guarded expressions were revalidated against Prometheus.

Dashboard: [http://localhost:3000/d/mom-performance/mom-performance](http://localhost:3000/d/mom-performance/mom-performance)

## 7. Bottleneck analysis

**Confirmed:** request latency increased from P50 13.24 ms at 10 clients to 26.39 ms at 20 clients, while measured throughput was approximately flat (647.47 vs. 628.01 req/s) for this small local endpoint test.

**Not established:** API saturation, database/Redis bottlenecks, queue wait, worker throughput, AI-stage bottlenecks, or upload/processing overhead. There was no database-heavy endpoint benchmark, no queued job, and no AI workload. PostgreSQL and Redis health checks passed, and the queue was empty.

**Resource constraint:** host free RAM was 2.41 GiB. This is a host-level observation and is not attributed to MOM containers; it was sufficient reason not to load CPU AI models in this run.

## 8. Changes made

- Updated `deploy/grafana/dashboards/performance.json` so unobserved job/transcription/faithfulness histograms and unavailable GPU memory render without fabricated zero-valued performance.
- Created this report at `reports/MOM_PERFORMANCE_REPORT.md`.
- No application behavior, Compose worker configuration, Docker image, or volume was changed.

## 9. Production-readiness assessment

This run **does not certify MOM as production-ready**. It confirms the API's lightweight config route handles a short 1–20 client burst with no HTTP errors, and confirms current API/database/Redis/Prometheus/Grafana connectivity. It does not validate an actual meeting upload, worker execution, model memory requirements, end-to-end output, retry/recovery, or sustained backend capacity.

Before making a production performance claim, run an isolated/staging end-to-end test with an authorized speech fixture and dedicated test account, adequate RAM/GPU resources, and test dependencies installed. Capture job lifecycle and pipeline metrics under that run. Consider adding a worker healthcheck and explicit resource limits after measuring the intended deployment hardware.

## Commands and tools used

Read-only inspection used `rg`, PowerShell file reads, `docker compose ls`, `docker ps`, `docker inspect`, `docker stats --no-stream`, `docker exec ... celery inspect active`, and `redis-cli LLEN mom`. The bounded load runner used Python standard-library `urllib` and `concurrent.futures` against `127.0.0.1:8000/api/auth/config`. Reliability and dashboard checks used HTTP requests to the API, Prometheus query/targets APIs, and Grafana's dashboard API.

No Docker prune, volume deletion, data deletion, database migration, image rebuild, GPU-worker change, or secret output was performed.

