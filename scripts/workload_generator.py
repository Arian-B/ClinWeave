"""Seeded concurrent synthetic workflow workload generator."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

WORKFLOW_PATHS = {
    "patient-registration": "/workflows/patient-registration",
    "laboratory-request": "/workflows/laboratory-request",
    "pharmacy-request": "/workflows/pharmacy-request",
    "billing": "/workflows/billing",
}
DEFAULT_DISTRIBUTION = {name: 0.25 for name in WORKFLOW_PATHS}


@dataclass(frozen=True)
class WorkloadConfig:
    base_url: str
    request_rate: float
    duration_seconds: float
    workflow_distribution: dict[str, float]
    seed: int
    max_concurrency: int = 20
    timeout_seconds: float = 5.0
    run_id: str = ""

    def validate(self) -> None:
        if self.request_rate <= 0:
            raise ValueError("request_rate must be greater than zero")
        if self.duration_seconds <= 0:
            raise ValueError("duration_seconds must be greater than zero")
        if self.max_concurrency < 1 or self.max_concurrency > 200:
            raise ValueError("max_concurrency must be between 1 and 200")
        if set(self.workflow_distribution) != set(WORKFLOW_PATHS):
            raise ValueError("workflow_distribution must contain exactly the four supported workflows")
        if any(weight < 0 for weight in self.workflow_distribution.values()):
            raise ValueError("workflow distribution weights cannot be negative")
        if sum(self.workflow_distribution.values()) <= 0:
            raise ValueError("workflow distribution must have a positive total")


@dataclass(frozen=True)
class WorkflowExecution:
    started_at_utc: str
    workflow: str
    correlation_id: str
    status_code: int | None
    duration_ms: float
    success: bool
    error: str | None


def parse_distribution(value: str | None) -> dict[str, float]:
    if not value:
        return dict(DEFAULT_DISTRIBUTION)
    result: dict[str, float] = {}
    for item in value.split(","):
        name, separator, weight = item.partition("=")
        if not separator or name not in WORKFLOW_PATHS:
            raise ValueError(f"invalid workflow distribution item: {item}")
        result[name] = float(weight)
    missing = set(WORKFLOW_PATHS) - set(result)
    if missing:
        raise ValueError(f"workflow distribution is missing: {', '.join(sorted(missing))}")
    return result


def choose_workflow(randomizer: random.Random, distribution: dict[str, float]) -> str:
    names = list(WORKFLOW_PATHS)
    return randomizer.choices(names, weights=[distribution[name] for name in names], k=1)[0]


def workflow_payload(workflow: str, seed: int, sequence: int) -> dict[str, Any]:
    patient_number = ((seed + sequence) % 999999) + 1
    patient_id = f"PAT-{patient_number:06d}"
    if workflow == "patient-registration":
        return {"patient_id": patient_id, "display_name": f"Synthetic Workload Patient {patient_number:06d}"}
    if workflow == "laboratory-request":
        return {"patient_id": patient_id, "test_code": "LAB-CBC01"}
    if workflow == "pharmacy-request":
        return {"patient_id": patient_id, "medication_code": "RX-ABC01", "quantity": 1 + (sequence % 3)}
    return {"patient_id": patient_id, "charge_code": "BILL-BASE01", "amount": "25.00"}


async def run_workload(config: WorkloadConfig) -> list[WorkflowExecution]:
    config.validate()
    randomizer = random.Random(config.seed)
    total_requests = max(1, int(config.request_rate * config.duration_seconds))
    semaphore = asyncio.Semaphore(config.max_concurrency)
    results: list[WorkflowExecution] = []

    async with httpx.AsyncClient(base_url=config.base_url, timeout=config.timeout_seconds) as client:
        async def execute(sequence: int, workflow: str) -> None:
            async with semaphore:
                started_at = datetime.now(timezone.utc).isoformat()
                started = time.perf_counter()
                run_scope = config.run_id or f"seed-{config.seed}"
                correlation_id = str(
                    uuid.uuid5(uuid.NAMESPACE_URL, f"clinweave-workload:{run_scope}:{config.seed}:{sequence}")
                )
                status_code: int | None = None
                error: str | None = None
                try:
                    response = await client.post(
                        WORKFLOW_PATHS[workflow],
                        json=workflow_payload(workflow, config.seed, sequence),
                        headers={"X-Correlation-ID": correlation_id},
                    )
                    status_code = response.status_code
                    if not 200 <= response.status_code < 300:
                        error = response.text[:240]
                except httpx.HTTPError as exc:
                    error = str(exc)
                results.append(
                    WorkflowExecution(
                        started_at_utc=started_at,
                        workflow=workflow,
                        correlation_id=correlation_id,
                        status_code=status_code,
                        duration_ms=round((time.perf_counter() - started) * 1000, 2),
                        success=error is None,
                        error=error,
                    )
                )

        tasks: list[asyncio.Task[None]] = []
        schedule_started = time.perf_counter()
        for sequence in range(total_requests):
            target_time = schedule_started + (sequence / config.request_rate)
            await asyncio.sleep(max(0.0, target_time - time.perf_counter()))
            tasks.append(asyncio.create_task(execute(sequence, choose_workflow(randomizer, config.workflow_distribution))))
        await asyncio.gather(*tasks)
    return sorted(results, key=lambda item: item.started_at_utc)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8100")
    parser.add_argument("--request-rate", type=float, required=True, help="requests per second")
    parser.add_argument("--duration-seconds", type=float, required=True)
    parser.add_argument("--workflow-distribution", help="workflow=weight,...")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--max-concurrency", type=int, default=20)
    parser.add_argument("--run-id", default="", help="run scope for unique reproducible correlation IDs")
    parser.add_argument("--output", type=Path)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = WorkloadConfig(
        base_url=args.base_url,
        request_rate=args.request_rate,
        duration_seconds=args.duration_seconds,
        workflow_distribution=parse_distribution(args.workflow_distribution),
        seed=args.seed,
        max_concurrency=args.max_concurrency,
        run_id=args.run_id,
    )
    results = asyncio.run(run_workload(config))
    payload = {"config": asdict(config), "results": [asdict(result) for result in results]}
    rendered = json.dumps(payload, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
