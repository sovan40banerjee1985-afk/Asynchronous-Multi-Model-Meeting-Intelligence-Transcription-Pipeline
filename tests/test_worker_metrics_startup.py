"""Worker metrics endpoint starts for both CPU and GPU roles."""

from types import SimpleNamespace

import pytest

from app.worker import tasks


@pytest.mark.parametrize("role", ["cpu", "gpu"])
def test_worker_ready_starts_metrics_and_heartbeat(role, monkeypatch):
    calls = []
    cfg = SimpleNamespace(
        worker_metrics_port=9101,
        preload_models=False,
        log_level="INFO",
        log_json=False,
    )
    monkeypatch.setattr(tasks, "ROLE", role)
    monkeypatch.setattr(tasks, "get_settings", lambda: cfg)
    monkeypatch.setattr(tasks, "setup_logging", lambda *_: None)
    monkeypatch.setattr(tasks, "init_sentry", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(tasks, "init_otel", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("prometheus_client.start_http_server", lambda port: calls.append(("metrics", port)))
    monkeypatch.setattr(tasks, "_health_loop", lambda stop: calls.append(("heartbeat", stop)))

    class Thread:
        def __init__(self, *, target, args, **kwargs):
            self.target, self.args = target, args

        def start(self):
            self.target(*self.args)

    monkeypatch.setattr(tasks.threading, "Thread", Thread)

    tasks._on_ready()

    assert calls[0] == ("metrics", 9101)
    assert calls[1][0] == "heartbeat"
