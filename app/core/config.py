"""All configuration, from environment variables (or .env). Fails fast in production on weak secrets."""
from __future__ import annotations

# central configuration manager

"""
CENTRAL APPLICATION CONFIGURATION

PROBLEM THIS FILE SOLVES:
Our MOM application needs many configuration values:
database URLs, Redis URLs, security secrets, upload limits,
AI model names, worker settings and rate limits.

Keeping these values scattered across multiple files makes
the application difficult to configure and maintain.

SOLUTION:
This file centralizes configuration using Pydantic Settings.

It reads values from:
1. Environment variables.
2. .env file.
3. Default values defined below.

It also validates configuration and prevents unsafe
production configuration from being accepted.

IMPORTANT:
The API and worker run as separate processes, but they can
load the same environment configuration.
"""

# lru_cache: caches the result of a function so repeated calls
# don't create a new Settings object every time.
from functools import lru_cache

# Path: represents filesystem paths in a platform-independent way.
from pathlib import Path

# Literal: restricts a value to a fixed set of allowed strings.
from typing import Literal

# SecretStr: hides sensitive values when the object is printed.
# model_validator: allows validation of the complete Settings object.
from pydantic import Field, SecretStr, model_validator

# BaseSettings: reads configuration from environment variables and .env.
# SettingsConfigDict: configures how Pydantic reads those values.
from pydantic_settings import BaseSettings, SettingsConfigDict


# ---------------------------------------------------------
# 1. DEVELOPMENT DEFAULT SECRETS
# ---------------------------------------------------------

# Fixed development-only JWT secret.
#
# This allows the API and worker to use the same development
# secret without requiring separate manual configuration.
#
# IMPORTANT:
# These values are public development defaults.
# They must never be used in production.
_DEV_JWT = "dev-only-jwt-secret-change-me-0123456789abcdef"

# Development-only Fernet encryption key.
#
# Production must use a real, securely generated Fernet key.
_DEV_FERNET = "ZGV2LW9ubHktZmVybmV0LWtleS1jaGFuZ2UtbWUhISE="


# ---------------------------------------------------------
# 2. CENTRAL SETTINGS CLASS
# ---------------------------------------------------------

class Settings(BaseSettings):

    # Tell Pydantic how to load configuration.
    model_config = SettingsConfigDict(
        env_file=".env",           # Read values from the .env file.
        extra="ignore",            # Ignore unknown .env/environment fields.
        case_sensitive=False       # Treat setting names as case-insensitive.
    )

    # -----------------------------------------------------
    # APPLICATION ENVIRONMENT
    # -----------------------------------------------------

    # Only "dev" or "prod" are accepted.
    # Defaults to development mode.
    env: Literal["dev", "prod"] = "dev"

    # Application logging configuration.
    log_level: str = "INFO"
    log_json: bool = True

    # -----------------------------------------------------
    # INFRASTRUCTURE CONFIGURATION
    # -----------------------------------------------------

    # Database connection URL.
    # Defaults to a local SQLite database for development.
    database_url: str = "sqlite:///./data/mom.db"

    # Redis connection URL.
    # Used by application infrastructure such as rate limiting,
    # job dispatching and event publishing, depending on usage.
    redis_url: str = "redis://localhost:6379/0"

    # Directory used for application data and uploaded files.
    data_dir: Path = Path("./data")

    # -----------------------------------------------------
    # AUTHENTICATION CONFIGURATION
    # -----------------------------------------------------

    # Secret used to sign and verify JWT tokens.
    #
    # SecretStr hides the value when Settings is printed.
    # To access the actual secret, use get_secret_value().
    jwt_secret: SecretStr = SecretStr(_DEV_JWT)

    # Algorithm used for JWT signing and verification.
    jwt_algorithm: str = "HS256"

    # Access token validity period.
    access_token_minutes: int = 60
    refresh_token_days: int = 30

    # Controls whether new users can register publicly.
    allow_public_registration: bool = True

    # Number of bcrypt hashing rounds.
    # Higher cost generally means more password-hashing work.
    bcrypt_rounds: int = 12

    # -----------------------------------------------------
    # PRIVACY AND ENCRYPTION CONFIGURATION
    # -----------------------------------------------------

    # Comma-separated Fernet encryption keys.
    #
    # First key is used for new encryption.
    # All configured keys can be used for decryption.
    #
    # This supports key rotation:
    # New data uses the latest key, while older data can still
    # be decrypted using previously configured keys.
    data_encryption_keys: SecretStr = SecretStr(_DEV_FERNET)

    # Default time before stored meeting data is eligible for retention cleanup.
    default_retention_hours: int = 24

    # How frequently the retention cleanup process runs.
    retention_sweep_minutes: int = 15

    # Number of overwrite passes used by the secure deletion implementation.
    secure_delete_passes: int = 1

    # -----------------------------------------------------
    # HTTP AND NETWORK SECURITY
    # -----------------------------------------------------

    # Comma-separated allowed CORS origins.
    # Empty means no additional cross-origin origins are configured.
    cors_origins: str = ""

    # Enables HTTPS enforcement and HSTS behavior.
    # Intended for production behind a TLS-terminating proxy.
    force_https: bool = False

    # Trusted reverse proxy IPs or CIDR ranges.
    #
    # Only trusted proxies should be allowed to supply
    # forwarded client IP/protocol headers.
    trusted_proxies: str = ""

    # Optional secret used to protect the Prometheus metrics endpoint.
    metrics_token: SecretStr = SecretStr("")

    # Controls whether API documentation endpoints are enabled.
    docs_enabled: bool = True

    # -----------------------------------------------------
    # UPLOAD AND MEDIA LIMITS
    # -----------------------------------------------------

    # Maximum size of an individual meeting upload in MB.
    max_upload_mb: int = 2048

    # Maximum size of an individual voice sample in MB.
    max_sample_mb: int = 100

    # Maximum aggregate request size for one upload request.
    # This includes the meeting video and all voice samples.
    max_request_mb: int = 2560

    # Maximum number of voice samples allowed per meeting.
    max_samples: int = 12

    # Maximum upload quota per user over a rolling 24-hour period.
    daily_upload_quota_mb: int = 20480

    # Maximum meeting media duration: 4 hours in seconds.
    max_media_seconds: int = 4 * 3600

    # Maximum voice sample duration in seconds.
    max_sample_seconds: int = 180

    # Minimum voice sample duration in seconds.
    min_sample_seconds: float = 3.0

    # Maximum time allowed for an FFmpeg operation.
    ffmpeg_timeout_seconds: int = 1800

    # CPU resource limit for FFmpeg processing.
    ffmpeg_cpu_seconds: int = 1500

    # Memory resource limit for FFmpeg processing.
    ffmpeg_memory_mb: int = 6144

    # Optional sandbox command used to run FFmpeg with restrictions.
    # For example, a bubblewrap command can isolate its execution.
    ffmpeg_wrapper: str = ""

    # -----------------------------------------------------
    # JOB QUEUE AND WORKER CONFIGURATION
    # -----------------------------------------------------

    # Maximum number of queued + running jobs system-wide.
    max_queue_depth: int = 20

    # Maximum simultaneous jobs allowed for one user.
    max_active_jobs_per_user: int = 2

    # Maximum permitted duration of a job.
    job_max_seconds: int = 3 * 3600

    # Maximum number of job processing attempts.
    job_max_attempts: int = 3

    # Delay before retrying a failed job.
    retry_backoff_seconds: int = 60

    # If a running job has no heartbeat for this duration,
    # it is considered potentially lost.
    stale_job_seconds: int = 300

    # Delay before redispatching a potentially lost job.
    redispatch_after_seconds: int = 1800

    # Grace period for queued jobs not confirmed as dispatched.
    undispatched_grace_seconds: int = 60

    # Whether jobs should be requeued during worker shutdown.
    requeue_on_shutdown: bool = True

    # Port used by the worker's metrics endpoint.
    worker_metrics_port: int = 9101

    # Expiration time for worker health information.
    worker_health_ttl_seconds: int = 90

    # -----------------------------------------------------
    # RATE-LIMIT CONFIGURATION
    # -----------------------------------------------------

    # Maximum login attempts per minute.
    rl_login_per_min: int = 10

    # Maximum registration attempts per hour.
    rl_register_per_hour: int = 5

    # Maximum job creation attempts per hour.
    rl_jobs_per_hour: int = 10

    # General authenticated API request limit per minute.
    rl_api_per_min: int = 240

    # -----------------------------------------------------
    # SERVER-SENT EVENTS CONFIGURATION
    # -----------------------------------------------------

    # How often an SSE heartbeat is sent.
    sse_heartbeat_seconds: int = 15

    # Maximum time an SSE connection can remain idle.
    sse_idle_timeout_seconds: int = 1800

    # Maximum total lifetime of an SSE connection.
    sse_max_seconds: int = 4 * 3600 + 600

    # Maximum number of events retained in the event stream.
    event_stream_maxlen: int = 1000

    # -----------------------------------------------------
    # AI MODEL CONFIGURATION (WORKER)
    # -----------------------------------------------------

    # Device selection: CPU, CUDA or automatic selection,
    # depending on how the worker interprets this setting.
    device: str = "auto"

    # Secret token used to authenticate with Hugging Face.
    hf_token: SecretStr = SecretStr("")

    # Speech recognition model.
    whisper_model: str = "medium.en"

    # Optional pinned Whisper model revision.
    whisper_revision: str = ""

    # Default transcription language.
    whisper_language: str = "en"

    # Speaker diarization model identifier.
    diarization_id: str = "pyannote/speaker-diarization-3.1"

    # Optional pinned diarization model revision.
    diarization_revision: str = ""

    # Speaker embedding model identifier.
    embedding_id: str = "pyannote/wespeaker-voxceleb-resnet34-LM"

    # Optional pinned embedding model revision.
    embedding_revision: str = ""

    # Hosted LLM provider used for minutes generation.
    llm_provider: Literal["groq", "gemini"] = "groq"
    groq_api_key: SecretStr = SecretStr("")
    groq_model: str = "openai/gpt-oss-20b"
    groq_request_timeout_seconds: int = Field(default=120, ge=1, le=600)

    # Gemini remains available as an optional hosted provider.
    gemini_api_key: SecretStr = SecretStr("")
    gemini_model: str = "gemini-3.8-flash"
    gemini_request_timeout_ms: int = Field(default=120_000, ge=1_000, le=600_000)

    # Optional independent claim judge for borderline minutes claims. "off" keeps the rule-based validator only.
    # It is a separate NLI model (never the minutes-generating LLM) and can only veto or lift borderline claims;
    # hard rules (unseen names/numbers, contradictions, question-only commitments) always win.
    faithfulness_judge: Literal["off", "nli"] = "off"
    faithfulness_judge_model: str = "cross-encoder/nli-deberta-v3-small"
    faithfulness_judge_threshold: float = Field(default=0.8, ge=0.5, le=0.99)
    faithfulness_judge_timeout_seconds: float = Field(default=5.0, ge=0.1, le=60.0)
    faithfulness_judge_budget_seconds: float = Field(default=30.0, ge=1.0, le=300.0)

    # Whether models should be loaded during worker startup.
    preload_models: bool = True

    # -----------------------------------------------------
    # AI PIPELINE TUNING
    # -----------------------------------------------------

    # Speaker matching confidence threshold.
    # This default has not yet been calibrated on labelled recordings.
    match_threshold: float = 0.35

    # Minimum margin between competing speaker matches.
    match_margin: float = 0.05

    # Probability below which a speaker result is treated as low confidence.
    low_confidence_prob: float = 0.5

    # Transcript length threshold that triggers long-transcript handling.
    long_transcript_tokens: int = 6000

    # Maximum tokens per transcript chunk.
    chunk_tokens: int = 3500

    # Overlap between consecutive transcript chunks.
    chunk_overlap_tokens: int = 300

    # Maximum number of characters used for contextual notes.
    context_notes_chars: int = 2400

    # Maximum generated tokens for the main LLM operation.
    llm_max_new_tokens: int = 1800

    # Maximum generated tokens for individual chunks.
    llm_chunk_max_new_tokens: int = 700

    # -----------------------------------------------------
    # OBSERVABILITY CONFIGURATION
    # -----------------------------------------------------

    # Optional Sentry error-monitoring connection.
    sentry_dsn: str = ""

    # Percentage of traces sampled by Sentry.
    sentry_traces_sample_rate: float = 0.0

    # OpenTelemetry collector endpoint.
    otel_exporter_otlp_endpoint: str = ""

    # Service name reported to monitoring systems.
    service_name: str = "mom-api"

    # -----------------------------------------------------
    # 3. CONVENIENCE PROPERTIES
    # -----------------------------------------------------

    # Convert COnfiguration into a list
    @property
    def cors_origin_list(self) -> list[str]:

        # Convert a comma-separated CORS string into a Python list.
        #
        # Example:
        # "https://example.com,https://app.example.com"
        #
        # Becomes:
        # ["https://example.com", "https://app.example.com"]

        return [
            o.strip()
            for o in self.cors_origins.split(",")
            if o.strip()
        ]

    # Prepares encryption keys
    # problem: Our application supports multiple encryption keys
    # this property converts the comma-separated configuration into a list that our encryption service can use
    @property
    def encryption_key_list(self) -> list[str]:

        # Get the actual secret value.
        # Split the comma-separated encryption keys.
        # Remove unnecessary spaces and empty values.
        #
        # This makes it easier for encryption code to work
        # with multiple keys during key rotation.

        return [
            k.strip()
            for k in self.data_encryption_keys.get_secret_value().split(",")
            if k.strip()
        ]

    # Provides the jobs directory
    # Problem: our application needs a consistent location for job-related files
    @property
    def jobs_dir(self) -> Path:

        # Build the directory where job data is stored.
        #
        # Example:
        # data_dir = ./data
        # jobs_dir = ./data/jobs

        return self.data_dir / "jobs"

    # -----------------------------------------------------
    # 4. PRODUCTION CONFIGURATION VALIDATION
    # -----------------------------------------------------

    # Prevent unsafe production configuration
    # this function checks whether the complete configuration is safe enough to run in production
    @model_validator(mode="after")
    def _prod_guard(self) -> Settings:

        # This validator runs after Pydantic has loaded and
        # validated the individual configuration fields.
        #
        # Its job is to check relationships and security rules
        # across the complete Settings object.

        if self.env == "prod":

            # Collect all unsafe configuration problems.
            # Instead of failing at the first problem,
            # report multiple problems together.
            problems = []

            # JWT SECRET VALIDATION
            #
            # Reject a short JWT secret or the known development secret.
            if (
                len(self.jwt_secret.get_secret_value()) < 32
                or self.jwt_secret.get_secret_value() == _DEV_JWT
            ):
                problems.append(
                    "JWT_SECRET must be a unique random string of at least 32 characters"
                )

            # ENCRYPTION KEY VALIDATION
            #
            # Reject the development key and reject an empty key list.
            if (
                _DEV_FERNET in self.encryption_key_list
                or not self.encryption_key_list
            ):
                problems.append(
                    "DATA_ENCRYPTION_KEYS must be set to real Fernet keys"
                )

            # DATABASE VALIDATION
            #
            # Production must use PostgreSQL instead of the
            # local SQLite development database.
            if self.database_url.startswith("sqlite"):
                problems.append(
                    "DATABASE_URL must point to PostgreSQL in production"
                )

            # HTTPS VALIDATION
            #
            # Production must enable HTTPS enforcement.
            # TLS is expected to terminate at the reverse proxy.
            if not self.force_https:
                problems.append(
                    "FORCE_HTTPS must be true in production (terminate TLS at the proxy)"
                )

            # If any production security checks failed,
            # prevent the application from starting with unsafe settings.
            if problems:
                raise ValueError(
                    "Unsafe production configuration: "
                    + "; ".join(problems)
                )

        # -------------------------------------------------
        # 5. TRUSTED PROXY VALIDATION
        # -------------------------------------------------

        # Import the network parser here.
        # It validates the IP addresses and CIDR ranges
        # configured in TRUSTED_PROXIES.
        from app.core.proxy import parse_networks

        try:

            # Ensure all configured trusted proxies are valid.
            parse_networks(self.trusted_proxies)

        except ValueError as e:

            # Convert the parsing error into a configuration error
            # that clearly identifies the problematic setting.
            raise ValueError(
                f"TRUSTED_PROXIES is not a valid list of IPs/CIDRs: {e}"
            ) from e

        # -------------------------------------------------
        # 6. JOB DURATION VALIDATION
        # -------------------------------------------------

        # Check the relationship between maximum job duration
        # and the stale-job timeout.
        if self.job_max_seconds + 600 <= self.stale_job_seconds:

            raise ValueError(
                "JOB_MAX_SECONDS must be larger than STALE_JOB_SECONDS"
            )

        # this during thee same thing but don't know why put
        if self.job_max_seconds <= self.stale_job_seconds:
            raise ValueError(
                "JOB_MAX_SECONDS must be larger than STALE_JOB_SECONDS"   
            )

        # Return the validated Settings object.
        return self


# ---------------------------------------------------------
# 7. CACHED SETTINGS FACTORY
# ---------------------------------------------------------

# Provides the configuration object
# Problem: Many parts of our application need config
# so instead of creating Settings obj we will take this one helps
# using @lru_cache -> cos settings is static won't change and using cache we are using singaltron pattern
@lru_cache
def get_settings() -> Settings:

    # Create the Settings object.
    #
    # Pydantic reads the environment variables and .env file,
    # applies defaults, converts types and runs validators.
    #
    # lru_cache means subsequent calls in this Python process
    # return the same Settings object rather than recreating it.
    return Settings()
