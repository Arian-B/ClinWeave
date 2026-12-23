# ClinWeave

ClinWeave is a research platform for incident-driven reliability and incident management in synthetic hospital microservice environments. It will correlate telemetry, build temporal dependency graphs, localize and explain likely root causes, assess workflow disruption, and recommend dependency-aware recovery actions.

Failure prediction, forecasting, and anomaly detection are outside the core research scope. No real patient data or production hospital infrastructure is required or permitted.

## Current status

Checkpoint 1.3 adds optional multimodal observability to the seven-container synthetic hospital microservices testbed. All services export OpenTelemetry traces, metrics, and structured logs through an OpenTelemetry Collector to Prometheus, Tempo, and Loki, with Grafana provisioning. Analytical engines, fault injection, and the frontend remain unimplemented.

## Local development

The project targets Python 3.11 or 3.12. The testbed image uses Python 3.12. Dependencies are declared in `pyproject.toml`; host dependencies are intentionally not installed by this checkpoint.

```powershell
py -3.12 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest
python -m uvicorn clinweave.app:app --reload
```

The analytical foundation health endpoint is available at `http://127.0.0.1:8000/health`.

## Synthetic testbed deployment

From PowerShell, run the following commands from this directory:

```powershell
docker compose up --build -d
python scripts/smoke_testbed.py
python scripts/smoke_observability.py
docker compose ps
docker compose down
```

Only the gateway is published to the host at `http://127.0.0.1:8100`. The other six services are reachable only through the internal `clinweave-net` Docker network.

Gateway workflow endpoints:

- `POST /workflows/patient-registration`
- `POST /workflows/laboratory-request`
- `POST /workflows/pharmacy-request`
- `POST /workflows/billing`

Every request may provide `X-Correlation-ID`; the gateway and downstream services propagate it. If omitted, the gateway creates one. Logs are JSON objects containing UTC timestamp, service name, operation, duration, status, and correlation ID.

The static `expected_dependency_manifest.json` is an evaluation reference only. It is not a graph generated from telemetry.

## Observability deployment

The observability stack is enabled by Compose and uses these host interfaces, all bound to loopback:

- Prometheus: `http://127.0.0.1:9090`
- Tempo query API: `http://127.0.0.1:3200`
- Loki query API: `http://127.0.0.1:3100`
- Grafana: `http://127.0.0.1:3000` (`admin` / `admin` for local development)

The services send OTLP/gRPC to the collector on the isolated Docker network. `OTEL_ENABLED` defaults to false outside Compose, and exporter initialization failures disable telemetry rather than stopping healthcare request handling. Routine `/health` requests are excluded from analytical spans, metrics, and application logs.

After deployment, run the bounded end-to-end check:

```powershell
python scripts/smoke_observability.py
```
