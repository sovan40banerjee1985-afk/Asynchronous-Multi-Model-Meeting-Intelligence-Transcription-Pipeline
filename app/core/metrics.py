"""Prometheus metrics. The API and the worker each expose their own registry (API: /metrics, worker: :9101)."""
from __future__ import annotations

# it purpose is to collect numerical measurments about our API and background workers so we can monitor application performace and health

# thigs we can measures:
# 1. How many joobs users create
# 2. How any uploads are rejected
# 3. How long transcriptiion takes
# 4. How may jobs fail or get retried
# 5. How much GPU memory our worker uses
# 6. Whether the worker is still alive


"""Prometheus metrics.

The API and worker each expose their own metrics endpoint:
- API: /metrics
- Worker: port 9101

This module defines the measurements that the MOM application wants
to collect. Other parts of the application update these metrics while
handling requests, uploads, jobs and AI processing.
"""

# Postpones evaluation of type annotations.

# Counter: tracks cumulative values that increase over time.
# Example: total jobs created or total failed uploads.
#
# Gauge: tracks values that can increase and decrease.
# Example: current GPU memory usage or current jobs by status.
#
# Histogram: measures distributions of numerical observations.
# Example: API response times or transcription durations.
from prometheus_client import Counter, Gauge, Histogram


# ---------------------------------------------------------
# HISTOGRAM BUCKET CONFIGURATION
# ---------------------------------------------------------

# Duration buckets for job and pipeline-stage measurements.
#
# Values are in seconds.
#
# Prometheus uses these boundaries to group observations.
# Example:
# If a job takes 100 seconds, it falls into the <= 120 second bucket.
#
# These buckets help understand how long jobs usually take
# and how many jobs exceed particular duration thresholds.
_JOB_BUCKETS = (
    30, 60, 120, 300, 600, 900, 1200,
    1800, 2700, 3600, 5400, 7200, 10800
)


# Smaller duration buckets for HTTP request measurements.
#
# Values are in seconds.
# They range from 5 milliseconds to 30 seconds.
#
# HTTP requests are generally expected to be much faster
# than complete background processing jobs.
_FAST = (
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25,
    0.5, 1, 2.5, 5, 10, 30
)


# ---------------------------------------------------------
# API REQUEST METRICS
# ---------------------------------------------------------

# Histogram measuring how long API requests take.
#
# Metric name:
# mom_http_request_duration_seconds
#
# Labels:
# method = HTTP method, such as GET or POST.
# route  = API route, such as /jobs/{job_id}.
# status = HTTP response status code, such as 200 or 404.
#
# Purpose:
# Measures API response-time distribution.
# Helps identify slow endpoints and latency problems.
#
# _FAST defines the histogram bucket boundaries in seconds.
HTTP_REQUEST_SECONDS = Histogram(
    "mom_http_request_duration_seconds",
    "API response time",
    ["method", "route", "status"],
    buckets=_FAST
)


# Counter tracking the total number of jobs accepted by the API.
#
# Increases whenever the application accepts a new job.
#
# Purpose:
# Measures job creation volume over time.
JOBS_CREATED = Counter(
    "mom_jobs_created_total",
    "Jobs accepted by the API"
)


# Gauge tracking the current number of jobs in each status.
#
# Label:
# status = job status, such as queued, running, completed or failed.
#
# Example:
# mom_jobs{status="running"} = 5
#
# Purpose:
# Shows the current distribution of jobs by status.
#
# This metric must be updated from the database or another
# authoritative source because a Gauge does not automatically
# know how many jobs exist.
JOBS_BY_STATUS = Gauge(
    "mom_jobs",
    "Jobs currently in each status (from the database)",
    ["status"]
)


# Counter tracking the total number of accepted upload bytes.
#
# Increases by the size of each accepted upload.
#
# Purpose:
# Measures total uploaded data volume.
UPLOAD_BYTES = Counter(
    "mom_upload_bytes_total",
    "Accepted upload bytes"
)


# Counter tracking rejected uploads.
#
# Label:
# reason = why the upload was rejected.
#
# Example reasons:
# - too_large
# - unsupported_media
# - quota_exceeded
#
# Purpose:
# Helps identify common upload failures.
UPLOAD_REJECTED = Counter(
    "mom_upload_rejected_total",
    "Rejected uploads",
    ["reason"]
)


# Counter tracking queue-dispatch failures.
#
# Increases when publishing a job to the queue is not confirmed.
#
# According to the description, the job remains queued
# and a sweeper is expected to attempt dispatch again.
#
# Purpose:
# Helps monitor queue-publishing reliability.
DISPATCH_FAILURES = Counter(
    "mom_dispatch_failures_total",
    "Queue publish not confirmed (job stays queued, sweeper re-sends)"
)


# Counter tracking duplicate create requests that return
# the original job instead of creating another job.
#
# Purpose:
# Measures how often idempotency prevents duplicate job creation.
IDEMPOTENT_REPLAYS = Counter(
    "mom_idempotent_replays_total",
    "Duplicate create requests answered with the original job"
)


# Counter tracking authentication-related events.
#
# Label:
# event = type of authentication event.
#
# Possible examples:
# - login_success
# - login_failure
# - registration
#
# Purpose:
# Provides numerical visibility into authentication activity.
AUTH_EVENTS = Counter(
    "mom_auth_events_total",
    "Auth events",
    ["event"]
)


# Counter tracking requests rejected by rate limiting.
#
# Label:
# scope = rate-limit category or scope.
#
# Example:
# login, register, api or jobs.
#
# Purpose:
# Measures how frequently rate limits are triggered.
RATE_LIMITED = Counter(
    "mom_rate_limited_total",
    "Requests rejected by the rate limiter",
    ["scope"]
)


# ---------------------------------------------------------
# BACKGROUND JOB METRICS
# ---------------------------------------------------------

# Counter tracking jobs that reach a terminal state.
#
# A terminal state is a final state in the job lifecycle,
# such as completed, failed or cancelled.
#
# Label:
# status = final job status.
#
# Purpose:
# Measures how many jobs finish in each final state.
JOBS_FINISHED = Counter(
    "mom_jobs_finished_total",
    "Jobs reaching a terminal state",
    ["status"]
)


# Counter tracking the number of retries scheduled
# after transient processing failures.
#
# Purpose:
# Helps measure how frequently jobs need another attempt.
JOB_RETRIES = Counter(
    "mom_job_retries_total",
    "Retries scheduled after a transient failure"
)


# Counter tracking jobs recovered by the sweeper.
#
# Label:
# reason = why the job needed recovery.
#
# Example reasons might include stale jobs or missed dispatch.
#
# Purpose:
# Helps monitor the job-recovery mechanism.
JOBS_RECOVERED = Counter(
    "mom_jobs_recovered_total",
    "Jobs recovered by the sweeper",
    ["reason"]
)


# Histogram measuring the total wall-clock duration
# of a successful job execution.
#
# Wall-clock duration means elapsed real time,
# rather than CPU processing time.
#
# Purpose:
# Helps understand how long successful MOM jobs take.
#
# _JOB_BUCKETS defines the duration ranges in seconds.
JOB_SECONDS = Histogram(
    "mom_job_duration_seconds",
    "Wall time of a successful job run",
    buckets=_JOB_BUCKETS
)


# Histogram measuring the duration of individual pipeline stages.
#
# Label:
# stage = name of the processing stage.
#
# Example:
# - preprocessing
# - transcription
# - diarization
# - summarization
#
# Purpose:
# Helps identify which pipeline stage is taking the most time.
STAGE_SECONDS = Histogram(
    "mom_stage_duration_seconds",
    "Wall time per pipeline stage",
    ["stage"],
    buckets=_JOB_BUCKETS
)


# Histogram measuring how long transcription takes.
#
# Purpose:
# Tracks the execution-time distribution of transcription.
TRANSCRIPTION_SECONDS = Histogram(
    "mom_transcription_duration_seconds",
    "Transcription wall time",
    buckets=_JOB_BUCKETS
)


# Histogram measuring the transcription real-time factor (RTF).
#
# RTF = transcription processing time / audio duration.
#
# Example:
# Audio duration = 60 seconds.
# Transcription processing time = 30 seconds.
# RTF = 30 / 60 = 0.5.
#
# Interpretation:
# RTF < 1: processing is faster than real time.
# RTF = 1: processing takes approximately the audio duration.
# RTF > 1: processing takes longer than the audio duration.
#
# Purpose:
# Measures transcription speed relative to audio length.
TRANSCRIPTION_RTF = Histogram(
    "mom_transcription_realtime_factor",
    "Transcription seconds per audio second",
    buckets=(0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1, 2, 5)
)


# ---------------------------------------------------------
# LLM METRICS
# ---------------------------------------------------------

# Histogram measuring how long LLM generation takes.
#
# Label:
# kind = type of LLM generation operation.
#
# Example:
# - summary
# - minutes
# - chunk_summary
#
# Purpose:
# Measures LLM response-generation latency.
LLM_SECONDS = Histogram(
    "mom_llm_generation_seconds",
    "LLM generation wall time",
    ["kind"],
    buckets=(1, 2, 5, 10, 20, 30, 60, 120, 300, 600)
)


# Counter tracking provider-reported or estimated tokens generated by the LLM.
#
# Increases by the number of generated tokens.
#
# Purpose:
# Helps monitor model output volume and estimate usage.
LLM_TOKENS = Counter(
    "mom_llm_tokens_generated_total",
    "Provider-reported or estimated tokens generated by the LLM"
)


# Counter tracking LLM outputs rejected by schema validation.
#
# Label:
# outcome = validation result or rejection category.
#
# Purpose:
# Helps monitor the reliability of structured LLM output.
LLM_INVALID_OUTPUT = Counter(
    "mom_llm_invalid_output_total",
    "LLM outputs rejected by schema validation",
    ["outcome"]
)


# ---------------------------------------------------------
# SPEAKER MATCHING AND OUTPUT QUALITY METRICS
# ---------------------------------------------------------

# Counter tracking speaker-matching outcomes.
#
# Label:
# reason = matching outcome or reason for the result.
#
# Purpose:
# Helps understand how frequently speaker matching succeeds,
# fails or produces uncertain results.
SPEAKER_MATCHES = Counter(
    "mom_speaker_matches_total",
    "Speaker matching outcomes",
    ["reason"]
)


# Histogram measuring the lexical grounding/faithfulness score
# of generated meeting minutes.
#
# The bucket boundaries range from 0.2 to 1.0.
#
# Purpose:
# Tracks the distribution of the application's minutes
# faithfulness scores.
#
# This measures the score produced by your own evaluation logic;
# it is not automatically a guarantee of factual correctness.
FAITHFULNESS = Histogram(
    "mom_minutes_faithfulness_score",
    "Lexical grounding score of generated minutes",
    buckets=(0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
)


# ---------------------------------------------------------
# WORKER HARDWARE AND HEALTH METRICS
# ---------------------------------------------------------

# Gauge tracking the amount of GPU memory currently in use.
#
# Unit: bytes.
#
# Purpose:
# Helps monitor GPU memory consumption on the worker.
GPU_MEM_USED = Gauge(
    "mom_gpu_memory_used_bytes",
    "GPU memory in use on the worker"
)


# Gauge tracking the total available GPU memory.
#
# Unit: bytes.
#
# Purpose:
# Provides the GPU memory capacity for comparison
# with GPU_MEM_USED.
GPU_MEM_TOTAL = Gauge(
    "mom_gpu_memory_total_bytes",
    "GPU memory capacity on the worker"
)


# Gauge indicating whether a model is currently loaded.
#
# Label:
# model = model identifier or model name.
#
# Expected values:
# 1 = model is loaded.
# 0 = model is not loaded.
#
# Purpose:
# Allows monitoring of model availability on the worker.
MODEL_LOADED = Gauge(
    "mom_model_loaded",
    "1 if the model is resident",
    ["model"]
)


# Gauge recording the Unix timestamp of the worker's last heartbeat.
#
# Unix timestamp = number of seconds since 1 January 1970 UTC.
#
# Example:
# If the worker updates this metric every 15 seconds,
# monitoring can check whether the timestamp is becoming stale.
#
# Purpose:
# Helps determine whether the worker is still reporting its health.
WORKER_HEARTBEAT = Gauge(
    "mom_worker_last_heartbeat_timestamp_seconds",
    "Unix time of the worker's last heartbeat"
)
