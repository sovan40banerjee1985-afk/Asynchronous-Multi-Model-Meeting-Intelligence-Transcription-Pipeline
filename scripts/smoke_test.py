"""End-to-end smoke test of a RUNNING deployment (API + PostgreSQL + Redis + Celery worker + models).

  python -m scripts.smoke_test --base-url http://localhost:8000 --audio meeting.wav
  python -m scripts.smoke_test --base-url https://minutes.example.com --audio meeting.mp3 --timeout 3600

Uses only the standard library. It registers a throw-away organisation (needs ALLOW_PUBLIC_REGISTRATION=true, as in
deploy/docker-compose.e2e.yml) or signs in with --email/--password, then walks one real recording through its whole life:

  health -> auth -> upload (Idempotency-Key) -> duplicate upload returns the SAME job -> processing completes ->
  minutes + transcript present -> downloads work -> another tenant cannot see it (404) -> live event stream ->
  delete -> data gone (410).

Exit status 0 only if every step passed. Use a recording with real speech (30-120 s is plenty).
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import secrets
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

PW = "Smoke-Test-Pw-1"
steps: list[tuple[str, bool, str]] = []


class Http:
    def __init__(self, base: str) -> None:
        self.base = base.rstrip("/")

    def call(self, method: str, path: str, *, token: str | None = None, body: bytes | None = None,
             headers: dict[str, str] | None = None, timeout: int = 60) -> tuple[int, dict[str, str], bytes]:
        h = dict(headers or {})
        if token:
            h["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(self.base + path, data=body, method=method, headers=h)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - operator-supplied URL
                return r.status, {k.lower(): v for k, v in r.headers.items()}, r.read()
        except urllib.error.HTTPError as e:
            return e.code, {k.lower(): v for k, v in e.headers.items()}, e.read()

    def json(self, method: str, path: str, payload: Any = None, **kw: Any) -> tuple[int, dict[str, str], Any]:
        body = json.dumps(payload).encode() if payload is not None else None
        status, hdrs, raw = self.call(method, path, body=body, headers={"Content-Type": "application/json"} if body else None, **kw)
        try:
            return status, hdrs, json.loads(raw or b"null")
        except json.JSONDecodeError:
            return status, hdrs, raw


def multipart(fields: dict[str, str], file_field: str, path: Path) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    out = b""
    for k, v in fields.items():
        out += f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
    ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    out += (f'--{boundary}\r\nContent-Disposition: form-data; name="{file_field}"; filename="{path.name}"\r\n'
            f"Content-Type: {ctype}\r\n\r\n").encode() + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    return out, f"multipart/form-data; boundary={boundary}"


def step(name: str, ok: bool, detail: str = "") -> bool:
    steps.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)
    return ok


def register(http: Http, tag: str) -> str:
    email = f"smoke-{secrets.token_hex(4)}-{tag}@example.com"
    status, _, body = http.json("POST", "/api/auth/register", {"tenant_name": f"Smoke {tag} {secrets.token_hex(2)}", "email": email, "password": PW})
    if status != 201:
        raise SystemExit(f"could not register ({status}): {body}. Is ALLOW_PUBLIC_REGISTRATION=true? Or pass --email/--password.")
    return str(body["access_token"])


def run(args: argparse.Namespace) -> bool:
    http = Http(args.base_url)
    audio = Path(args.audio)

    s, _, _ = http.json("GET", "/healthz")
    if not step("liveness /healthz", s == 200):
        return False
    s, _, body = http.json("GET", "/readyz")
    if not step("readiness /readyz (database + Redis reachable)", s == 200, str(body)):
        return False

    if args.email:
        s, _, body = http.json("POST", "/api/auth/login", {"email": args.email, "password": args.password})
        if not step("sign in", s == 200):
            return False
        token = body["access_token"]
    else:
        token = register(http, "a")
        step("register a throw-away organisation", True)
    s, _, me = http.json("GET", "/api/auth/me", token=token)
    step("authenticated request", s == 200 and bool(me.get("tenant_id")))

    key = f"smoke-{uuid.uuid4()}"
    fields = {"recording_consent": "true", "title": "Smoke test meeting"}
    body, ctype = multipart(fields, "video", audio)
    hdrs = {"Content-Type": ctype, "Idempotency-Key": key}
    status, resp_h, raw = http.call("POST", "/api/jobs", token=token, body=body, headers=hdrs, timeout=600)
    created = json.loads(raw or b"{}")
    if not step("upload accepted (202)", status == 202 and "job_id" in created, f"HTTP {status} {created}"):
        return False
    job_id = created["job_id"]

    status, resp_h, raw = http.call("POST", "/api/jobs", token=token, body=body, headers=hdrs, timeout=600)
    again = json.loads(raw or b"{}")
    step("retry with the SAME Idempotency-Key returns the original job, not a duplicate",
         status == 200 and again.get("job_id") == job_id and resp_h.get("idempotent-replay") == "true", f"HTTP {status}")
    s, _, jobs = http.json("GET", "/api/jobs", token=token)
    step("exactly one job exists", s == 200 and len(jobs) == 1, f"{len(jobs) if isinstance(jobs, list) else '?'} job(s)")

    deadline, last = time.time() + args.timeout, ""
    job: dict[str, Any] = {}
    while time.time() < deadline:
        s, _, job = http.json("GET", f"/api/jobs/{job_id}", token=token)
        line = f"{job.get('status')} {job.get('stage') or ''} {round((job.get('progress') or 0) * 100)}% {job.get('stage_label') or ''}"
        if line != last:
            print("        " + line.strip(), flush=True)
            last = line
        if job.get("status") in ("done", "error", "cancelled"):
            break
        time.sleep(3)
    if not step("processing finished successfully", job.get("status") == "done", f"status={job.get('status')} {job.get('error_message') or ''}"):
        return False

    s, _, result = http.json("GET", f"/api/jobs/{job_id}/result", token=token)
    m = (result or {}).get("minutes") or {}
    step("minutes are present and structured", s == 200 and bool(m.get("summary")) and isinstance(m.get("action_items"), list),
         f"{len(m.get('decisions', []))} decisions, {len(m.get('action_items', []))} action items")
    step("transcript is present", bool((result or {}).get("transcript", "").strip()))
    q = (result or {}).get("job", {}).get("quality") or {}
    step("quality metrics recorded", "faithfulness_score" in q and "asr_mean_word_prob" in q,
         f"faithfulness {q.get('faithfulness_score')}, ASR confidence {q.get('asr_mean_word_prob')}, flags {q.get('faithfulness_flags')}")
    s1, _, md = http.call("GET", f"/api/jobs/{job_id}/minutes.md", token=token)
    s2, _, tx = http.call("GET", f"/api/jobs/{job_id}/transcript.txt", token=token)
    step("downloads work", s1 == 200 and b"## Summary" in md and s2 == 200 and len(tx) > 10)

    other = register(http, "b")
    s, _, _ = http.json("GET", f"/api/jobs/{job_id}", token=other)
    s2, _, _ = http.json("GET", f"/api/jobs/{job_id}/result", token=other)
    step("another organisation cannot see the job (404)", s == 404 and s2 == 404)

    status, _, raw = http.call("GET", f"/api/jobs/{job_id}/events", token=token, timeout=30)
    step("event stream replays the finished job and closes", status == 200 and b'"type": "done"' in raw)

    s, _, _ = http.json("DELETE", f"/api/jobs/{job_id}", token=token)
    step("delete accepted (204)", s == 204)
    s, _, _ = http.json("GET", f"/api/jobs/{job_id}/result", token=token)
    step("data is gone afterwards (410)", s == 410)
    return all(ok for _, ok, _ in steps)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--audio", required=True, help="a recording with real speech (wav/mp3/mp4/...)")
    ap.add_argument("--email")
    ap.add_argument("--password", default=PW)
    ap.add_argument("--timeout", type=int, default=1800, help="seconds to wait for processing")
    args = ap.parse_args()
    if not Path(args.audio).is_file():
        raise SystemExit(f"audio file not found: {args.audio}")
    ok = run(args)
    failed = [n for n, good, _ in steps if not good]
    print(f"\n{len(steps) - len(failed)}/{len(steps)} steps passed" + (f"; FAILED: {', '.join(failed)}" if failed else ""))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
