import sys
from types import ModuleType, SimpleNamespace

import pytest
from pydantic import SecretStr

from app.core.config import Settings
from app.domain.errors import JobCancelled, PermanentJobError, TransientJobError
from app.infra.ml.llm import Llm
from app.infra.ml.registry import ModelRegistry


class FakeModels:
    def __init__(self, chunks=None, error=None):
        self.chunks = chunks or []
        self.error = error
        self.calls = []

    def generate_content_stream(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return iter(self.chunks)


class FakeClient:
    def __init__(self, chunks=None, error=None):
        self.models = FakeModels(chunks, error)


def make_llm(client):
    cfg = SimpleNamespace(
        gemini_api_key=SecretStr("test-only-key"),
        gemini_model="gemini-test-flash",
        gemini_request_timeout_ms=45_000,
    )
    return Llm(cfg, client=client)


def test_gemini_settings_read_key_as_secret_and_model_from_environment(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-only-secret")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test-flash")
    monkeypatch.setenv("GEMINI_REQUEST_TIMEOUT_MS", "45000")
    settings = Settings(_env_file=None)

    assert settings.gemini_api_key.get_secret_value() == "test-only-secret"
    assert settings.gemini_model == "gemini-test-flash"
    assert settings.gemini_request_timeout_ms == 45_000
    assert "test-only-secret" not in repr(settings.gemini_api_key)


def test_sdk_client_uses_secret_key_and_explicit_timeout_without_network(monkeypatch):
    captured = {}
    google_module = ModuleType("google")
    genai_module = ModuleType("google.genai")
    genai_module.types = SimpleNamespace(
        HttpOptions=lambda *, timeout: {"timeout": timeout},
    )

    def client_factory(*, api_key, http_options):
        captured.update(api_key=api_key, http_options=http_options)
        return FakeClient()

    genai_module.Client = client_factory
    google_module.genai = genai_module
    monkeypatch.setitem(sys.modules, "google", google_module)
    monkeypatch.setitem(sys.modules, "google.genai", genai_module)

    settings = SimpleNamespace(
        gemini_api_key=SecretStr("test-only-secret"),
        gemini_model="gemini-test-flash",
        gemini_request_timeout_ms=45_000,
    )
    Llm(settings)

    assert captured == {
        "api_key": "test-only-secret",
        "http_options": {"timeout": 45_000},
    }


def test_generate_preserves_system_and_chat_prompts_and_streams_text():
    client = FakeClient(
        [
            SimpleNamespace(text='{"summary":'),
            SimpleNamespace(
                text='"Done"}',
                usage_metadata=SimpleNamespace(candidates_token_count=12),
            ),
        ]
    )
    llm = make_llm(client)
    token_updates = []

    result = llm.generate(
        [
            {"role": "system", "content": "Keep the existing rules."},
            {"role": "user", "content": "Summarize this transcript."},
            {"role": "assistant", "content": "Prior draft."},
            {"role": "user", "content": "Repair it."},
        ],
        max_new_tokens=80,
        on_token=token_updates.append,
    )

    call = client.models.calls[0]
    assert result == '{"summary":"Done"}'
    assert call["model"] == "gemini-test-flash"
    assert call["config"]["system_instruction"] == "Keep the existing rules."
    assert call["config"]["max_output_tokens"] == 80
    assert "temperature" not in call["config"]
    assert call["config"]["thinking_config"] == {"thinking_level": "low"}
    assert call["contents"][1]["role"] == "model"
    assert call["contents"][1]["parts"][0]["text"] == "Prior draft."
    assert token_updates == [0, 0, 12]


@pytest.mark.parametrize("status", [400, 401, 403, 404, 402])
def test_permanent_api_errors_are_not_marked_retryable(status):
    error = RuntimeError("provider response must not be exposed")
    error.code = status
    llm = make_llm(FakeClient(error=error))

    with pytest.raises(PermanentJobError, match=f"HTTP {status}") as caught:
        llm.generate([], max_new_tokens=20)
    assert "provider response" not in str(caught.value)


@pytest.mark.parametrize("status", [408, 429, 500, 503])
def test_rate_limit_server_and_timeout_statuses_are_retryable(status, monkeypatch):
    monkeypatch.setattr("app.infra.ml.llm.time.sleep", lambda _: None)
    error = RuntimeError("provider response must not be exposed")
    error.code = status
    llm = make_llm(FakeClient(error=error))

    with pytest.raises(TransientJobError, match=f"HTTP {status}") as caught:
        llm.generate([], max_new_tokens=20)
    assert "provider response" not in str(caught.value)
    assert len(llm.client.models.calls) == 3


def test_network_timeout_is_retryable(monkeypatch):
    monkeypatch.setattr("app.infra.ml.llm.time.sleep", lambda _: None)
    llm = make_llm(FakeClient(error=TimeoutError("private details")))
    with pytest.raises(TransientJobError, match="timed out"):
        llm.generate([], max_new_tokens=20)
    assert len(llm.client.models.calls) == 3


def test_gemini_503_retries_with_bounded_backoff_then_returns_stream(monkeypatch):
    class SequencedModels:
        def __init__(self):
            self.calls = 0

        def generate_content_stream(self, **kwargs):
            self.calls += 1
            if self.calls < 3:
                error = RuntimeError("provider detail must not leak")
                error.code = 503
                raise error
            return iter([SimpleNamespace(text='{"summary":"ok"}')])

    delays = []
    monkeypatch.setattr("app.infra.ml.llm.time.sleep", delays.append)
    monkeypatch.setattr("app.infra.ml.llm.random.uniform", lambda low, high: high)
    client = SimpleNamespace(models=SequencedModels())
    llm = make_llm(client)

    assert llm.generate([], max_new_tokens=20) == '{"summary":"ok"}'
    assert client.models.calls == 3
    assert delays == [0.5, 1.0]


@pytest.mark.parametrize("status", [401, 403])
def test_authentication_error_is_not_retried(monkeypatch, status):
    calls = []
    sleeps = []

    class AuthModels:
        def generate_content_stream(self, **kwargs):
            calls.append(kwargs)
            error = RuntimeError("private provider details")
            error.code = status
            raise error

    monkeypatch.setattr("app.infra.ml.llm.time.sleep", sleeps.append)
    llm = make_llm(SimpleNamespace(models=AuthModels()))
    with pytest.raises(PermanentJobError, match=f"HTTP {status}"):
        llm.generate([], max_new_tokens=20)
    assert len(calls) == 1
    assert sleeps == []


def test_stream_failure_after_text_does_not_issue_duplicate_generation(monkeypatch):
    calls = []

    class PartialModels:
        def generate_content_stream(self, **kwargs):
            calls.append(kwargs)

            def chunks():
                yield SimpleNamespace(text="partial")
                error = RuntimeError("service unavailable")
                error.code = 503
                raise error

            return chunks()

    monkeypatch.setattr(
        "app.infra.ml.llm.time.sleep",
        lambda *_: pytest.fail("partial output must not be retried"),
    )
    llm = make_llm(SimpleNamespace(models=PartialModels()))
    with pytest.raises(TransientJobError, match="HTTP 503"):
        llm.generate([], max_new_tokens=20)
    assert len(calls) == 1


def test_cancellation_is_checked_before_a_provider_retry(monkeypatch):
    calls = []
    sleeps = []

    class UnavailableModels:
        def generate_content_stream(self, **kwargs):
            calls.append(kwargs)
            error = RuntimeError("unavailable")
            error.code = 503
            raise error

    monkeypatch.setattr("app.infra.ml.llm.time.sleep", sleeps.append)
    llm = make_llm(SimpleNamespace(models=UnavailableModels()))

    def cancel(_token_count):
        raise JobCancelled()

    with pytest.raises(JobCancelled):
        llm.generate([], max_new_tokens=20, on_token=cancel)
    assert len(calls) == 1
    assert sleeps == []


def test_empty_or_malformed_stream_is_left_to_minutes_writer_validation():
    llm = make_llm(FakeClient([SimpleNamespace(text=None)]))
    assert llm.generate([], max_new_tokens=20) == ""


def test_missing_usage_metadata_uses_local_output_token_estimate():
    client = FakeClient([SimpleNamespace(text="abcd efgh")])
    updates = []
    llm = make_llm(client)

    llm.generate([], max_new_tokens=20, on_token=updates.append)

    assert updates == [0, 3]


def test_non_text_part_does_not_abort_the_stream_or_trigger_provider_retry():
    class NonTextChunk:
        candidates = [SimpleNamespace(content=SimpleNamespace(parts=[SimpleNamespace(text=None)]))]

        @property
        def text(self):
            raise ValueError("text accessor rejects non-text parts")

    llm = make_llm(FakeClient([NonTextChunk()]))
    assert llm.generate([], max_new_tokens=20) == ""


def test_missing_api_key_fails_permanently_without_client_creation():
    cfg = SimpleNamespace(
        gemini_api_key=SecretStr(""),
        gemini_model="gemini-test-flash",
    )
    with pytest.raises(PermanentJobError, match="not configured"):
        Llm(cfg)


def test_registry_preload_does_not_construct_or_call_hosted_llm(monkeypatch):
    registry = ModelRegistry(SimpleNamespace(device="cpu"))
    loaded = []

    monkeypatch.setattr(registry, "diarizer", lambda: loaded.append("diarizer"))
    monkeypatch.setattr(registry, "embedder", lambda: loaded.append("embedder"))
    monkeypatch.setattr(registry, "asr", lambda: loaded.append("asr"))
    monkeypatch.setattr(
        registry,
        "llm",
        lambda: pytest.fail("preload must not construct or call Gemini"),
    )

    registry.preload()

    assert loaded == ["diarizer", "embedder", "asr"]
