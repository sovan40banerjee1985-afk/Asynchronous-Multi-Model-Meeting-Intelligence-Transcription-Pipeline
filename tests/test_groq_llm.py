from __future__ import annotations

import builtins
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest
from pydantic import SecretStr

from app.core.config import Settings
from app.domain.errors import JobCancelled, PermanentJobError, TransientJobError
from app.infra.ml.groq_llm import GroqLlm
from app.infra.ml.registry import ModelRegistry
from app.worker.minutes_writer import MinutesWriter, WriterConfig


GOOD_MINUTES = json.dumps({
    "summary": "We decided to ship.",
    "discussion_points": ["Release"],
    "decisions": ["Ship Friday"],
    "action_items": [{"action": "Write notes", "owner": "Ben"}],
})


class FakeCompletions:
    def __init__(self, streams=None, errors=None):
        self.streams = list(streams or [])
        self.errors = list(errors or [])
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.errors:
            error = self.errors.pop(0)
            if error is not None:
                raise error
        stream = self.streams.pop(0) if self.streams else []
        if not kwargs.get("stream", True):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=stream))]
            )
        return iter(stream)


class FakeClient:
    def __init__(self, streams=None, errors=None):
        self.chat = SimpleNamespace(
            completions=FakeCompletions(streams=streams, errors=errors)
        )


def chunk(text=None, *, usage=None, choices=True):
    choice_list = (
        [SimpleNamespace(delta=SimpleNamespace(content=text))] if choices else []
    )
    return SimpleNamespace(choices=choice_list, usage=usage)


def make_llm(client):
    cfg = SimpleNamespace(
        groq_api_key=SecretStr("test-only-key"),
        groq_model="openai/gpt-oss-20b",
        groq_request_timeout_seconds=37,
    )
    return GroqLlm(cfg, client=client)


def test_settings_load_groq_provider_and_secret_from_environment(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-only-secret")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setenv("GROQ_REQUEST_TIMEOUT_SECONDS", "37")
    settings = Settings(_env_file=None)

    assert settings.llm_provider == "groq"
    assert settings.groq_model == "openai/gpt-oss-20b"
    assert settings.groq_request_timeout_seconds == 37
    assert settings.groq_api_key.get_secret_value() == "test-only-secret"
    assert "test-only-secret" not in repr(settings.groq_api_key)


def test_official_sdk_client_is_configured_without_exposing_key(monkeypatch):
    captured = {}
    groq_module = ModuleType("groq")

    def factory(**kwargs):
        captured.update(kwargs)
        return FakeClient()

    groq_module.Groq = factory
    monkeypatch.setitem(sys.modules, "groq", groq_module)
    cfg = SimpleNamespace(
        groq_api_key=SecretStr("test-only-secret"),
        groq_model="openai/gpt-oss-20b",
        groq_request_timeout_seconds=37,
    )
    llm = GroqLlm(cfg)

    assert llm.model == "openai/gpt-oss-20b"
    assert captured == {
        "api_key": "test-only-secret",
        "base_url": "https://api.groq.com",
        "timeout": 37,
        "max_retries": 0,
    }


def test_sdk_chat_completions_url_contains_one_openai_v1_prefix(monkeypatch):
    captured = {}
    groq_module = ModuleType("groq")

    def factory(**kwargs):
        captured.update(kwargs)
        return FakeClient()

    groq_module.Groq = factory
    monkeypatch.setitem(sys.modules, "groq", groq_module)
    cfg = SimpleNamespace(
        groq_api_key=SecretStr("test-only-secret"),
        groq_model="openai/gpt-oss-20b",
        groq_request_timeout_seconds=37,
    )
    GroqLlm(cfg)

    # Groq SDK 1.7.0's Chat Completions resource posts to this path.
    final_url = captured["base_url"].rstrip("/") + "/openai/v1/chat/completions"
    assert final_url == "https://api.groq.com/openai/v1/chat/completions"
    assert final_url.count("/openai/v1") == 1


def test_generation_streams_existing_messages_and_reports_completion_usage():
    client = FakeClient(
        streams=[[
            chunk('{"summary":'),
            chunk('"done"}', usage=SimpleNamespace(completion_tokens=19)),
        ]]
    )
    llm = make_llm(client)
    updates = []
    messages = [
        {"role": "system", "content": "Keep MOM's instructions."},
        {"role": "user", "content": "Generate minutes."},
    ]

    result = llm.generate(messages, max_new_tokens=700, on_token=updates.append)

    call = client.chat.completions.calls[0]
    assert result == '{"summary":"done"}'
    assert call["model"] == "openai/gpt-oss-20b"
    assert call["messages"] == messages
    assert call["max_completion_tokens"] == 700
    assert call["stream"] is True
    assert "stream_options" not in call
    assert call["reasoning_effort"] == "low"
    assert "response_format" not in call
    assert updates == [0, 0, 19]


def test_successful_non_streaming_generation():
    client = FakeClient(streams=['{"summary":"complete"}'])
    llm = make_llm(client)

    result = llm.generate([{"role": "user", "content": "Generate minutes."}], max_new_tokens=80)

    assert result == '{"summary":"complete"}'
    assert client.chat.completions.calls[0]["stream"] is False
    assert "stream_options" not in client.chat.completions.calls[0]


def test_token_estimate_used_when_stream_omits_usage():
    llm = make_llm(FakeClient(streams=[[chunk("minutes")]]))
    updates = []
    assert llm.generate([], max_new_tokens=10, on_token=updates.append) == "minutes"
    assert updates == [0, 2]


def test_cancellation_during_stream_propagates_without_another_request():
    client = FakeClient(streams=[[chunk("one"), chunk("two")]])
    llm = make_llm(client)
    checks = 0

    def cancel_after_first(_count):
        nonlocal checks
        checks += 1
        if checks == 2:
            raise JobCancelled("cancelled")

    with pytest.raises(JobCancelled):
        llm.generate([], max_new_tokens=20, on_token=cancel_after_first)
    assert len(client.chat.completions.calls) == 1


@pytest.mark.parametrize("status", [401, 403, 400])
def test_auth_and_other_client_errors_are_permanent_and_sanitized(status, monkeypatch):
    error = RuntimeError("secret response body must not leak")
    error.status_code = status
    client = FakeClient(errors=[error])
    monkeypatch.setattr("app.infra.ml.groq_llm.time.sleep", lambda _: None)
    with pytest.raises(PermanentJobError, match=f"HTTP {status}") as caught:
        make_llm(client).generate([], max_new_tokens=10)
    assert "secret response" not in str(caught.value)
    assert len(client.chat.completions.calls) == 1


@pytest.mark.parametrize("status", [429, 500, 503])
def test_transient_http_errors_retry_three_bounded_attempts(status, monkeypatch):
    error = RuntimeError("provider body must not leak")
    error.status_code = status
    client = FakeClient(errors=[error, error, error])
    delays = []
    monkeypatch.setattr("app.infra.ml.groq_llm.time.sleep", delays.append)
    monkeypatch.setattr("app.infra.ml.groq_llm.random.uniform", lambda low, high: high)
    with pytest.raises(TransientJobError, match=f"HTTP {status}") as caught:
        make_llm(client).generate([], max_new_tokens=10)
    assert "provider body" not in str(caught.value)
    assert len(client.chat.completions.calls) == 3
    assert delays == [0.5, 1.0]


def test_rate_limit_retry_respects_retry_after_header(monkeypatch):
    error = RuntimeError("rate limit")
    error.status_code = 429
    error.response = SimpleNamespace(headers={"retry-after": "7"})
    client = FakeClient(errors=[error, None], streams=['{"ok":true}'])
    delays = []
    monkeypatch.setattr("app.infra.ml.groq_llm.time.sleep", delays.append)

    assert make_llm(client).generate([], max_new_tokens=10) == '{"ok":true}'
    assert delays == [7.0]


def test_timeout_retries_but_partial_stream_is_not_duplicated(monkeypatch):
    monkeypatch.setattr("app.infra.ml.groq_llm.time.sleep", lambda _: None)
    timeout_client = FakeClient(errors=[TimeoutError(), TimeoutError(), TimeoutError()])
    with pytest.raises(TransientJobError, match="timed out"):
        make_llm(timeout_client).generate([], max_new_tokens=10)
    assert len(timeout_client.chat.completions.calls) == 3

    failure = RuntimeError("temporary")
    failure.status_code = 503
    partial = FakeClient(streams=[[chunk("partial")]], errors=[])
    # A stream that emits data and then fails must never cause duplicate generation.
    def create_then_fail(**kwargs):
        partial.chat.completions.calls.append(kwargs)

        def chunks():
            yield chunk("partial")
            raise failure

        return chunks()

    partial.chat.completions.create = create_then_fail
    with pytest.raises(TransientJobError, match="HTTP 503"):
        make_llm(partial).generate([], max_new_tokens=10, on_token=lambda _n: None)
    assert len(partial.chat.completions.calls) == 1


def test_connection_failure_is_retried_with_bounded_attempts(monkeypatch):
    APIConnectionError = type("APIConnectionError", (Exception,), {})
    client = FakeClient(errors=[APIConnectionError(), APIConnectionError(), APIConnectionError()])
    delays = []
    monkeypatch.setattr("app.infra.ml.groq_llm.time.sleep", delays.append)
    monkeypatch.setattr("app.infra.ml.groq_llm.random.uniform", lambda low, high: high)

    with pytest.raises(TransientJobError, match="connection failed"):
        make_llm(client).generate([], max_new_tokens=10)

    assert len(client.chat.completions.calls) == 3
    assert delays == [0.5, 1.0]


def test_failure_logs_safe_structured_diagnostics_without_provider_body(caplog, monkeypatch):
    error = RuntimeError("transcript text and bearer secret must not be logged")
    error.status_code = 429
    error.body = {"error": {"code": "rate_limit_exceeded", "message": "private request text"}}
    error.response = SimpleNamespace(headers={"x-request-id": "req_123"})
    client = FakeClient(errors=[error, error, error])
    monkeypatch.setattr("app.infra.ml.groq_llm.time.sleep", lambda _: None)

    with caplog.at_level("ERROR", logger="app.infra.ml.groq_llm"):
        with pytest.raises(TransientJobError):
            make_llm(client).generate([], max_new_tokens=10)

    records = [record for record in caplog.records if record.message == "Groq request failed"]
    assert len(records) == 3
    assert records[-1].provider == "groq"
    assert records[-1].model == "openai/gpt-oss-20b"
    assert records[-1].retry_attempt == 3
    assert records[-1].exception_class == "RuntimeError"
    assert records[-1].http_status == 429
    assert records[-1].provider_error_code == "rate_limit_exceeded"
    assert records[-1].provider_request_id == "req_123"
    assert records[-1].error_category == "rate_limit"
    assert "transcript text" not in caplog.text
    assert "private request text" not in caplog.text
    assert "bearer secret" not in caplog.text


def test_empty_or_malformed_output_is_returned_for_minutes_writer_validation():
    llm = make_llm(FakeClient(streams=["not json"]))
    assert llm.generate([], max_new_tokens=20) == "not json"


def test_groq_output_uses_existing_minutes_schema_repair_and_validation():
    client = FakeClient(streams=["not json", GOOD_MINUTES])
    llm = make_llm(client)
    writer = MinutesWriter(llm, WriterConfig())

    minutes = writer.write(meta={"title": "Test"}, speakers=["S0"], lines=["S0: Hello"])

    assert minutes.summary == "We decided to ship."
    assert len(client.chat.completions.calls) == 2
    assert "rejected" in client.chat.completions.calls[1]["messages"][-1]["content"]


def test_registry_selects_groq_or_optional_gemini(monkeypatch):
    from app.infra.ml.groq_llm import GroqLlm
    from app.infra.ml.llm import Llm

    groq_registry = ModelRegistry(SimpleNamespace(device="cpu", llm_provider="groq"))
    gemini_registry = ModelRegistry(SimpleNamespace(device="cpu", llm_provider="gemini"))
    monkeypatch.setattr(groq_registry, "_get", lambda name, factory: (name, factory))
    monkeypatch.setattr(gemini_registry, "_get", lambda name, factory: (name, factory))

    assert groq_registry.llm() == ("llm", GroqLlm)
    assert gemini_registry.llm() == ("llm", Llm)


def test_active_groq_generation_does_not_import_transformers(monkeypatch):
    real_import = builtins.__import__
    imports = []

    def guarded_import(name, *args, **kwargs):
        if name == "transformers" or name.startswith("transformers."):
            imports.append(name)
            raise AssertionError("active hosted LLM must not load local Transformers models")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    client = FakeClient(streams=['{"ok":true}'])
    assert make_llm(client).generate([], max_new_tokens=10) == '{"ok":true}'
    assert imports == []
