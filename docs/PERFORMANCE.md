# Performance evidence

The current captured benchmark is in [`reports/performance/REPORT.md`](../reports/performance/REPORT.md); raw API and resource samples are in that directory. It exercised 2,700 requests against public `GET /api/auth/config`, with request totals 100/500/1,000 and concurrency 1/5/10. All returned success. Maximum observed throughput was 714.69 req/s; best observed P95 was 20.93 ms. These values come from separate stages and are not one combined result.

This endpoint is lightweight and does not invoke database job creation, uploads, ASR, diarization, or LLM processing. Therefore the figures do not represent AI pipeline performance or production capacity. A suitable consented sample recording was unavailable; AI end-to-end and stage timing remain pending. CPU/RSS are Prometheus process samples pooled over the run and are coarse, not per-stage container resource attribution.

Reproduce with the local services running:

```powershell
.\.venv\Scripts\python.exe reports/performance/benchmark_api.py
```

The Grafana performance dashboard and Prometheus scrape definitions are already provisioned under `deploy/`. No genuine screenshots are present; capture screenshots manually from the live dashboard if visual evidence is needed, with the dashboard time range visible.
