# ClinWeave

ClinWeave is a research platform for incident-driven reliability and incident management in synthetic hospital microservice environments. It will correlate telemetry, build temporal dependency graphs, localize and explain likely root causes, assess workflow disruption, and recommend dependency-aware recovery actions.

Failure prediction, forecasting, and anomaly detection are outside the core research scope. No real patient data or production hospital infrastructure is required or permitted.

## Current status

Checkpoint 1.6 adds offline temporal dependency graph construction and leakage-safe feature engineering over the Checkpoint 1.5 pilot artifacts. ML training and PyTorch Geometric conversion remain unimplemented.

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

## Workload generation

The seeded workload generator exercises all four gateway workflows concurrently. Distribution weights must name all workflows:

```powershell
python scripts/workload_generator.py `
  --request-rate 2 `
  --duration-seconds 30 `
  --seed 42 `
  --workflow-distribution "patient-registration=1,laboratory-request=2,pharmacy-request=2,billing=1" `
  --output artifacts/workload-results.json
```

`request-rate` controls scheduled requests per second, `duration-seconds` controls the generation window, and `seed` makes workflow selection and synthetic request identifiers reproducible.

## Controlled scenarios

Fault control is available only through `docker compose exec`; no public fault-control HTTP endpoint exists. Supported scenarios are:

- `latency`: severity is added latency in seconds, bounded to 5 seconds.
- `http_503`: requests receive synthetic HTTP 503 responses.
- `intermittent`: severity is a 0–1 failure probability for synthetic HTTP 503 responses.

Dry-run planning:

```powershell
python scripts/run_scenario.py `
  --target-service lab `
  --fault-type intermittent `
  --severity 0.5 `
  --baseline-seconds 15 `
  --fault-seconds 20 `
  --recovery-seconds 15 `
  --request-rate 2 `
  --seed 42 `
  --dry-run
```

The scenario runner writes `artifacts/scenarios/<timestamp-id>/ground_truth/incident_manifest.json` and `observations/workflow_results.json`. Ground-truth fault labels remain separate from telemetry and observed workflow results. The runner clears the container-local fault configuration in a `finally` block and the service automatically expires stale configurations.

Trace verification in `scripts/smoke_observability.py` loads `expected_dependency_manifest.json` only as evaluation ground truth, fetches actual Tempo traces, and verifies parent-child CLIENT→SERVER span relationships for every expected dependency edge.

## Dataset collection

`scripts/collect_dataset.py` runs incidents sequentially, records actual UTC phase boundaries and fault-control timestamps from each scenario, and collects telemetry over those recorded windows. Workflow correlation IDs are deterministic within a run scope and unique across runs. Collection waits only for the configured bounded ingestion period; missing metrics, logs, traces, query failures, and incomplete traces are recorded as data-quality issues rather than fabricated.

Dry-run a small pilot plan without starting scenarios:

```powershell
python scripts/collect_dataset.py `
  --campaign-id pilot-001 `
  --pilot `
  --baseline-seconds 60 `
  --fault-seconds 60 `
  --recovery-seconds 60 `
  --request-rate 1 `
  --seed 42 `
  --dry-run
```

After the testbed is already running, execute the pilot and collect real telemetry:

```powershell
python scripts/collect_dataset.py `
  --campaign-id pilot-001 `
  --pilot `
  --baseline-seconds 60 `
  --fault-seconds 60 `
  --recovery-seconds 60 `
  --request-rate 1 `
  --seed 42
```

Resume incomplete incidents without duplicating completed ones:

```powershell
python scripts/collect_dataset.py --campaign-id pilot-001 --pilot --resume
```

Use `--ingestion-wait-seconds` and `--poll-interval-seconds` to control bounded
collection polling. The output schema is documented in `docs/dataset-schema.md`.
No full campaign is generated by this checkpoint, and the collector does not
train models or extract analytical features.

## Offline graph dataset construction

The graph builder reads existing artifacts only; it does not contact telemetry
services or start incidents. It constructs dependency edges exclusively from
actual CLIENT-to-SERVER parent-child relationships in retrieved Tempo traces.
The static expected dependency manifest is not used to fill missing edges.

```powershell
.\.venv\Scripts\python.exe scripts\build_graph_dataset.py `
  --input artifacts\datasets\pilot-001 `
  --output artifacts\datasets\pilot-001\graph_dataset_1_6 `
  --window-seconds 10
```

Audit only the generated quality reports by inspecting:

```powershell
Get-Content artifacts\datasets\pilot-001\graph_dataset_1_6\quality_summary.json
Get-ChildItem artifacts\datasets\pilot-001\graph_dataset_1_6\scenarios\*\quality\data_quality.json
```

Features use only observations available in each timestamp window and prior
baseline observations. Fault labels, target services, phase names, scenario
configuration, and run IDs are stored separately or used only for audit and
supervision. See `docs/dataset-schema.md` for the output contract and feature
definitions.
