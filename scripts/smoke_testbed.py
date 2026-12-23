"""Exercise all gateway workflows against a running Docker deployment."""

from __future__ import annotations

import sys
import uuid

import httpx


BASE_URL = "http://127.0.0.1:8100"

WORKFLOWS = [
    ("patient-registration", {"patient_id": "PAT-000001", "display_name": "Synthetic Patient 000001"}),
    ("laboratory-request", {"patient_id": "PAT-000001", "test_code": "LAB-CBC01"}),
    ("pharmacy-request", {"patient_id": "PAT-000001", "medication_code": "RX-ABC01", "quantity": 2}),
    ("billing", {"patient_id": "PAT-000001", "charge_code": "BILL-BASE01", "amount": "25.00"}),
]


def main() -> int:
    with httpx.Client(base_url=BASE_URL, timeout=5.0) as client:
        health = client.get("/health")
        health.raise_for_status()
        print(f"health: {health.json()}")
        for name, payload in WORKFLOWS:
            correlation_id = str(uuid.uuid4())
            response = client.post(
                f"/workflows/{name}",
                json=payload,
                headers={"X-Correlation-ID": correlation_id},
            )
            response.raise_for_status()
            body = response.json()
            assert body["workflow"] == name
            assert body["correlation_id"] == correlation_id
            assert response.headers["X-Correlation-ID"] == correlation_id
            print(f"{name}: {body}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (httpx.HTTPError, AssertionError) as exc:
        print(f"smoke test failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
