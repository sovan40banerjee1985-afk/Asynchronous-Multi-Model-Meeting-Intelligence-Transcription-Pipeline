# Architecture

MOM separates HTTP request handling from long-running media and model work. The base production Compose file contains Caddy, API, PostgreSQL, Redis, a one-at-a-time worker, a maintenance worker, Celery Beat, Prometheus, Grafana, and Alertmanager. The CPU override uses the derived Groq-compatible worker image.

```mermaid
flowchart LR
  Client --> API[FastAPI]
  API --> Auth[Authentication and tenant-scoped validation]
  API --> DB[(PostgreSQL)]
  API --> Store[(Shared data volume)]
  API --> Redis[(Redis broker and streams)]
  Redis --> Worker[Celery processing worker]
  Redis --> Maintenance[Maintenance worker]
  Worker --> Media[FFmpeg and FFprobe]
  Media --> ASR[faster-whisper]
  Media --> Diar[pyannote diarization]
  ASR --> Match[Speaker matching]
  Diar --> Match
  Match --> LLM[Groq or configured Gemini]
  LLM --> DB
  API --> Prom[Prometheus]
  Worker --> Prom
  Prom --> Grafana
  Prom --> Alertmanager
```

The API writes job metadata and dispatches tasks. Celery uses Redis as its broker; PostgreSQL remains the source of truth for job state and results. The worker publishes progress events to Redis Streams, and clients consume these through SSE. Local file storage is a Docker data volume mounted by API and worker. There is no S3, RabbitMQ, or Kubernetes component in this deployment.

Metrics are exposed by the API at `/metrics` and worker at port 9101. Prometheus scrape targets and interval are defined in `deploy/prometheus.yml`; provisioned Grafana dashboards live under `deploy/grafana/`.
