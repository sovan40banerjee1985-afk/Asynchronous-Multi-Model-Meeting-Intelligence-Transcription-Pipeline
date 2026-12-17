# Local setup

## Prerequisites

Python 3.12; Docker Engine/Desktop with Compose for the complete service stack; FFmpeg and FFprobe for local media operations. Hosted LLM generation requires a configured provider key. Gated model access may require `HF_TOKEN`.

## Configure and run

1. Copy `.env.example` to `.env` and fill required local values. Do not commit `.env`.
2. Start the CPU development stack (the override selects CPU inference and the Groq-compatible derived worker):

   ```powershell
   docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.cpu.yml --env-file .env up -d --build
   ```

3. Apply migrations and create an initial administrator:

   ```powershell
   docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.cpu.yml --env-file .env exec api alembic upgrade head
   docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.cpu.yml --env-file .env exec api python -m scripts.manage create-admin --tenant "Local" --email you@example.com
   ```

4. Check `http://127.0.0.1:8000/healthz` and `http://127.0.0.1:8000/readyz`. API, Prometheus, and Grafana are loopback-bound in the CPU override/base Compose configuration. The Prometheus worker target is `worker:9101` on the internal Compose network.
5. Stop services while retaining named volumes:

   ```powershell
   docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.cpu.yml --env-file .env down
   ```

The base production Compose configuration uses Caddy and a one-shot migration service; the CPU development override configures its worker image and loopback API port. Inspect `deploy/docker-compose.yml`, `deploy/docker-compose.cpu.yml`, and `.env.example` for the actual settings before adapting deployment commands.

## Python tests

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
$env:OPENBLAS_NUM_THREADS='1'; $env:ENV='dev'; $env:FORCE_HTTPS='false'
python -m pytest -q
```

Installing development requirements is only needed when setting up a fresh environment; do not upgrade packages merely to run the existing tests.
