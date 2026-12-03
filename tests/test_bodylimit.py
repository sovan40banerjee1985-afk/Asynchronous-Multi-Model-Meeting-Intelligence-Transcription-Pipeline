import asyncio

from app.core.bodylimit import BodyLimitMiddleware


def run(coro):
    return asyncio.run(coro)


async def echo_app(scope, receive, send):
    """A tiny app that reads the whole body, like a form parser would, then answers 200."""
    total = 0
    while True:
        msg = await receive()
        if msg["type"] == "http.disconnect":
            # a real parser would blow up here; emulate FastAPI turning that into a 400
            await send({"type": "http.response.start", "status": 400, "headers": []})
            await send({"type": "http.response.body", "body": b"bad body"})
            return
        total += len(msg.get("body", b""))
        if not msg.get("more_body"):
            break
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": str(total).encode()})


async def call(app, *, method="POST", path="/api/jobs", chunks=(b"x",), content_length=None):
    headers = [] if content_length is None else [(b"content-length", str(content_length).encode())]
    scope = {"type": "http", "method": method, "path": path, "headers": headers}
    queue = list(chunks)

    async def receive():
        if not queue:
            return {"type": "http.disconnect"}
        body = queue.pop(0)
        return {"type": "http.request", "body": body, "more_body": bool(queue)}

    sent = []

    async def send(msg):
        sent.append(msg)

    await app(scope, receive, send)
    start = next(m for m in sent if m["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return start["status"], body


def mk(upload=1000, default=100):
    return BodyLimitMiddleware(echo_app, upload_path="/api/jobs", upload_limit=upload, default_limit=default)


def test_under_limit_passes():
    status, body = run(call(mk(), chunks=[b"a" * 400, b"b" * 400], content_length=800))
    assert (status, body) == (200, b"800")


def test_declared_content_length_over_limit_rejected_without_reading():
    status, body = run(call(mk(), chunks=[b"a"], content_length=5000))
    assert status == 413 and b"payload_too_large" in body


def test_lying_or_missing_content_length_is_caught_on_actual_bytes():
    # chunked / no content-length: attacker streams more than the cap
    status, body = run(call(mk(), chunks=[b"a" * 600, b"b" * 600]))
    assert status == 413 and b"payload_too_large" in body     # not the app's 400, and not 200


def test_other_paths_use_the_small_default_limit():
    status, _ = run(call(mk(), path="/api/auth/login", chunks=[b"a" * 150], content_length=150))
    assert status == 413
    status, _ = run(call(mk(), path="/api/auth/login", chunks=[b"a" * 50], content_length=50))
    assert status == 200


def test_get_requests_are_not_limited():
    status, _ = run(call(mk(), method="GET", chunks=[b"a" * 5000]))
    assert status == 200
