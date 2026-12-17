"""Bounded standard-library API benchmark plus Prometheus resource sampling.

Run from the repository root with: .venv/Scripts/python reports/performance/benchmark_api.py
"""
from __future__ import annotations

import concurrent.futures
import csv
import json
import math
import statistics
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
API = "http://127.0.0.1:8000/api/auth/config"
PROM = "http://127.0.0.1:9090/api/v1/query"


def query_promql(expr: str) -> float | None:
    url = PROM + "?" + urllib.parse.urlencode({"query": expr})
    try:
        with urllib.request.urlopen(url, timeout=4) as response:
            values = json.load(response)["data"]["result"]
        return float(values[0]["value"][1]) if values else None
    except Exception:
        return None


def request_once(_: int) -> tuple[float, bool, int | str]:
    started = time.perf_counter()
    status: int | str
    try:
        with urllib.request.urlopen(API, timeout=10) as response:
            response.read()
            status = response.status
        success = 200 <= status < 300
    except urllib.error.HTTPError as error:
        status, success = error.code, False
        error.read()
    except Exception as error:
        status, success = type(error).__name__, False
    return time.perf_counter() - started, success, status


def nearest_rank(samples: list[float], quantile: float) -> float:
    ordered = sorted(samples)
    return ordered[max(0, math.ceil(quantile * len(ordered)) - 1)]


def main() -> None:
    rows: list[dict[str, object]] = []
    samples: list[dict[str, object]] = []
    sampling = True

    def sample_resources() -> None:
        while sampling:
            now = datetime.now(timezone.utc).isoformat()
            for role, job in (("api", "mom-api"), ("worker", "mom-worker")):
                cpu = query_promql(f'rate(process_cpu_seconds_total{{job="{job}"}}[1m])')
                ram = query_promql(f'process_resident_memory_bytes{{job="{job}"}}')
                samples.append({"timestamp_utc": now, "role": role, "cpu_cores": cpu, "ram_bytes": ram})
            time.sleep(2)

    sampler = threading.Thread(target=sample_resources, daemon=True)
    sampler.start()
    try:
        for total in (100, 500, 1000):
            for concurrency in (1, 5, 10):
                wall_start = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                    results = list(pool.map(request_once, range(total)))
                elapsed = time.perf_counter() - wall_start
                latencies = [result[0] for result in results]
                successes = sum(result[1] for result in results)
                counts: dict[str, int] = {}
                for _, _, status in results:
                    counts[str(status)] = counts.get(str(status), 0) + 1
                rows.append({
                    "requests": total, "concurrency": concurrency, "successful": successes,
                    "failed": total - successes, "error_rate_percent": 100 * (total - successes) / total,
                    "average_latency_ms": statistics.mean(latencies) * 1000,
                    "p50_latency_ms": nearest_rank(latencies, .50) * 1000,
                    "p95_latency_ms": nearest_rank(latencies, .95) * 1000,
                    "p99_latency_ms": nearest_rank(latencies, .99) * 1000,
                    "throughput_requests_per_second": total / elapsed,
                    "wall_seconds": elapsed, "http_status_counts": json.dumps(counts, sort_keys=True),
                })
                print(f"done requests={total} concurrency={concurrency} ok={successes}/{total} elapsed={elapsed:.2f}s", flush=True)
    finally:
        sampling = False
        sampler.join(timeout=5)
    with (OUT / "api_results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with (OUT / "resource_samples.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=("timestamp_utc", "role", "cpu_cores", "ram_bytes"))
        writer.writeheader()
        writer.writerows(samples)


if __name__ == "__main__":
    main()
