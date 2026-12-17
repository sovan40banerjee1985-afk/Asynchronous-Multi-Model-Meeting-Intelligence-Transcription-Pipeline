# MOM performance benchmark

**Run:** 2026-12-17 (local time UTC samples)  
**Scope:** Existing CPU Compose deployment; bounded localhost API load and Prometheus process observations.

## Method

`benchmark_api.py` uses only Python's standard library and the public `GET /api/auth/config` endpoint. It performs 9 sequential workload stages: request totals 100, 500, and 1,000, each at concurrency 1, 5, and 10. Each stage uses a thread pool capped at the stated concurrency, a 10 second per-request timeout, and no credentials because the selected endpoint is public. It records wall time, per-request latency, status counts, throughput (requests divided by stage wall time), and error percentage. Latency percentiles use nearest rank. This exercises a lightweight config endpoint; it does not represent authenticated CRUD, uploads, or sustained service capacity.

During the run, every two seconds the script queried Prometheus for `rate(process_cpu_seconds_total{job=...}[1m])` and `process_resident_memory_bytes` for `mom-api` and `mom-worker`. CPU is in process CPU cores and memory in bytes. These are Prometheus samples, not host/container totals.

## Environment and service checks

- Windows host, repository `.venv`, running Docker Compose CPU override.
- API `http://127.0.0.1:8000`; Prometheus `http://127.0.0.1:9090`.
- Before benchmark, `/readyz` returned ready. Prometheus `mom-api` and `mom-worker` scrape targets were both `UP`.
- The test recording search found no suitable consented audio asset (only `data/mom.db` outside the virtual environment). No job was submitted.

## API results

See [`api_results.csv`](api_results.csv) for all metrics and status counts.

| Requests | Concurrency | Success | Fail | Avg ms | P50 ms | P95 ms | P99 ms | Req/s | Error % |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 1 | 100 | 0 | 5.19 | 3.24 | 16.91 | 27.54 | 188.94 | 0 |
| 100 | 5 | 100 | 0 | 7.99 | 7.55 | 11.88 | 23.10 | 613.12 | 0 |
| 100 | 10 | 100 | 0 | 100.01 | 14.88 | 866.97 | 869.13 | 99.44 | 0 |
| 500 | 1 | 500 | 0 | 4.83 | 3.26 | 17.12 | 28.23 | 205.82 | 0 |
| 500 | 5 | 500 | 0 | 7.31 | 6.54 | 13.81 | 22.53 | 671.28 | 0 |
| 500 | 10 | 500 | 0 | 13.81 | 13.02 | 21.26 | 29.89 | 714.69 | 0 |
| 1,000 | 1 | 1,000 | 0 | 5.87 | 3.29 | 23.76 | 30.68 | 169.55 | 0 |
| 1,000 | 5 | 1,000 | 0 | 7.73 | 6.71 | 16.74 | 28.42 | 637.50 | 0 |
| 1,000 | 10 | 1,000 | 0 | 14.91 | 14.32 | 20.93 | 33.20 | 666.61 | 0 |

The 100-request/concurrency-10 stage had an anomalous latency tail (P95 about 867 ms) despite all responses succeeding. Retain this result; do not use the faster later runs to imply the outlier did not occur. This dataset is too small and the stage durations too short to diagnose its cause.

## CPU and RAM observations

See [`resource_samples.csv`](resource_samples.csv). Eight sample pairs were captured (each pair about two seconds apart) during the whole run. Consequently these averages/peaks are coarse and pooled across all nine stages, not per-stage attribution.

| Process | Average CPU cores | Peak CPU cores | Average RSS MiB | Peak RSS MiB |
|---|---:|---:|---:|---:|
| API | 0.0408 | 0.1022 | 108.60 | 115.55 |
| Worker | 0.0032 | 0.0033 | 343.94 | 343.94 |

No GPU metrics are reported: this is a CPU worker deployment.

## AI pipeline

Pending. No suitable consented sample recording was found, so no upload/job was initiated and no external Groq/ASR/diarization request was made. `ai_pipeline_results.csv` records the missing run explicitly. Therefore upload-to-completion, transcription duration/RTF, LLM generation, total processing time, job ID, and outcome were not measured.

## Monitoring configuration inspected

Prometheus scrapes API `api:8000/metrics` as `mom-api` and worker `worker:9101/metrics` as `mom-worker`, at a 15 second scrape interval. The API and worker process CPU panels use `rate(process_cpu_seconds_total[5m])`; RSS panels use `process_resident_memory_bytes`. Existing dashboard panels use histogram buckets with `histogram_quantile` for latency distributions and `rate`/`increase` for counters. GPU memory is guarded on positive total capacity, so it is not represented as a CPU measurement. No dashboard or application metric changes were needed for this run.

## Tests

- Focused: `tests/test_worker_metrics_startup.py` — **2 passed**.
- Full suite — **372 passed, 2 skipped**, exit code 0; 74 warnings.
- Environment: `OPENBLAS_NUM_THREADS=1`, `ENV=dev`, `FORCE_HTTPS=false`, existing `.venv`.

## Reproduction

From repository root with the Compose services running:

```powershell
.\.venv\Scripts\python.exe reports/performance/benchmark_api.py
```

To reproduce test verification:

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:ENV='dev'; $env:FORCE_HTTPS='false'
.\.venv\Scripts\python.exe -m pytest -q tests/test_worker_metrics_startup.py
.\.venv\Scripts\python.exe -m pytest -q
```

## Interpretation and resume-safe conclusion

The local service returned 2,700/2,700 successful responses for a lightweight public config request. This demonstrates a bounded local API smoke/load exercise and a repeatable harness, not production-scale capacity. The anomalous 100-at-10 latency tail should be investigated with repeated runs before comparative claims. No AI pipeline performance claim is supported by this run. A resume-safe statement is: “Built and ran a reproducible bounded API benchmark (100–1,000 requests, concurrency 1–10) against a local FastAPI deployment and captured Prometheus process metrics; all requests succeeded; AI end-to-end performance remains unmeasured pending a consented fixture.”
