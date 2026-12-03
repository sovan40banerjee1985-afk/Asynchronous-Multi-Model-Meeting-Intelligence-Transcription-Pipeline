.PHONY: install test skips test-js lint format typecheck check eval-minutes eval-selftest e2e-up e2e-smoke e2e-down
PY ?= python3

install:            ## dev environment (add requirements-worker.txt deps only if you need the ML stack)
	$(PY) -m pip install -r requirements-dev.txt

test:               ## all tests (tests needing optional packages skip themselves)
	$(PY) -m pytest -q

skips:              ## list every skipped test with the reason (missing package / binary), to get them running
	$(PY) -m pytest -q -rs

test-js:            ## browser-side logic (SSE parser, upload retry) under Node
	node tests/js/sse_parser.test.js
	node tests/js/upload_retry.test.js

lint:
	ruff check .
	ruff format --check .

format:
	ruff check --fix .
	ruff format .

typecheck:
	mypy app

check: lint typecheck test test-js   ## everything CI runs

eval-minutes:       ## run the REAL model (worker environment) over eval/cases and gate on quality
	$(PY) -m scripts.evaluate_minutes --cases eval/cases --out eval/report.json \
	    --max-hallucinated-decisions 0 --max-invented-deadlines 0 --max-hallucinated-actions 0 \
	    --min-decision-f1 0.8 --min-action-f1 0.7

eval-selftest:      ## verify the scorer itself (no model, no GPU): it must reject hallucinated minutes
	$(PY) -m pytest -q tests/test_evaluation.py tests/test_eval_cases.py tests/test_evaluate_cli.py

e2e-up:             ## needs docker; export HF_TOKEN first
	docker compose -f deploy/docker-compose.e2e.yml up -d --build

e2e-smoke:          ## AUDIO=path/to/speech.wav make e2e-smoke
	$(PY) -m scripts.smoke_test --base-url http://localhost:8000 --audio $(AUDIO)

e2e-down:
	docker compose -f deploy/docker-compose.e2e.yml down -v
