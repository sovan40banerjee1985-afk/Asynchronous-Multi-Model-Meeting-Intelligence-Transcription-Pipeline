# Processing workflow

1. An authenticated client submits a multipart recording and metadata to `POST /api/jobs`, including an idempotency key and explicit recording consent.
2. FastAPI checks user/tenant scope, request and media limits, admission capacity, and file integrity. Media is placed in job-isolated storage; job state and metadata are persisted in PostgreSQL.
3. The API dispatches the processing task through Celery and Redis. The request returns an accepted job identifier rather than waiting for model inference.
4. The worker claims the job through a guarded state transition, validates/extracts media with FFprobe/FFmpeg, and runs diarization and ASR. Transcript segments are combined with speaker information and optional profile matches.
5. The minutes writer calls the configured LLM, validates structured output, and applies grounding checks. Results and model/quality metadata are persisted; transcript and minutes are encrypted at rest.
6. Progress is published through Redis Streams and delivered by SSE. Clients can also query job status and retrieve results through authenticated, tenant-scoped routes.

Retries, checkpoints, cooperative cancellation, crash recovery, retention cleanup, and warm shutdown are implemented in the worker and service layers. Exact runtime durations depend on media length, model loading, host resources, and external provider latency.
