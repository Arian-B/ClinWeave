# ClinWeave Architecture

## Status of this document

This document separates the planned research architecture from delivered components. Checkpoint 1.5 adds a reproducible dataset collection layer on top of the Checkpoint 1.4 workload and controlled fault experiments; analytical correlation, graph analysis, and recovery logic remain planned.

## Planned data flow

1. Synthetic healthcare microservices generate deterministic records and workflow events.
2. Future observability adapters may collect synthetic metrics, logs, and distributed traces without connecting to production systems.
3. An incident session normalizes and correlates telemetry over a defined time window.
4. A temporal dependency-graph component represents service relationships and incident-time evidence.
5. Root-cause analysis ranks likely initiating services or components using graph-based analytical methods.
6. Explanation components attach supporting telemetry and dependency evidence to each ranking.
7. Workflow-impact analysis maps affected services to synthetic healthcare workflows.
8. Recovery planning produces prioritized recommendations that respect service dependencies.
9. Experiment pipelines evaluate the analytical components against generated, versioned scenarios.

The project does not include failure prediction, forecasting, or anomaly detection in the core flow.

## Implemented testbed boundaries

The seven independently running containers are:

- `gateway`: public orchestration boundary; the only published service.
- `auth`: synthetic authorization check.
- `ehr`: patient registration and synthetic workflow context.
- `lab`: laboratory workflow handler.
- `pharmacy`: pharmacy workflow handler.
- `billing`: billing workflow handler.
- `records-store`: stateless deterministic record-ID responder; it is not a database.

The implemented dependency topology is represented separately in `expected_dependency_manifest.json`:

```text
gateway -> auth, ehr, lab, pharmacy, billing
ehr -> records-store
lab -> ehr, records-store
pharmacy -> ehr, records-store
billing -> records-store
```

Each downstream call uses HTTPX and propagates `X-Correlation-ID`. `HTTP_TIMEOUT_SECONDS` configures client timeouts. Services return an `error` object containing `code`, `message`, `service`, and `correlation_id` for validation and downstream failures. Request logs are structured JSON with UTC timestamps.

The Docker deployment uses two networks. All seven services remain on the isolated internal `clinweave-net` network for service discovery and backend communication. The `gateway` additionally joins the standard bridge network `clinweave-ingress`, which allows Docker Desktop to forward the existing `127.0.0.1:8100:8000` mapping to Windows. No other service joins the ingress network or publishes a host port.

## Observability boundary

Each service initializes the OpenTelemetry Python SDK only when `OTEL_ENABLED=true` and `OTEL_EXPORTER_OTLP_ENDPOINT` is set. FastAPI and HTTPX instrumentors create server and downstream client spans. The service runtime exports OTLP/gRPC traces, metrics, and logs to `otel-collector:4317`. Exporter setup is guarded so a missing or unavailable collector does not crash a healthcare service.

The manual metrics are:

- `clinweave_http_requests_total`
- `clinweave_http_errors_total`
- `clinweave_http_request_duration_ms`

Their only dimensions are bounded `service`, route-template, and status values. Patient identifiers and correlation IDs are never metric labels. Application logs retain the correlation ID and add current trace and span IDs when a span is active. Routine `/health` requests are excluded from FastAPI analytical spans and manual metrics/logs.

The collector configuration routes OTLP traces to Tempo, metrics to its Prometheus exporter for Prometheus scraping, and logs to Loki through OTLP/HTTP. Grafana is provisioned with Prometheus, Tempo, and Loki data sources plus a basic service request/error/duration dashboard. Component versions are explicitly pinned in `compose.yaml`:

- OpenTelemetry Collector Contrib `0.109.0`
- Prometheus `v2.54.1`
- Tempo `2.6.1`
- Loki `3.1.1`
- Grafana `11.2.0`

The observability containers use `clinweave-observability`; only the collector also joins `clinweave-net` to receive telemetry. Prometheus, Tempo, Loki, and Grafana additionally join the non-internal `clinweave-observability-ingress` bridge network so Docker Desktop can publish their existing localhost-only ports: `9090`, `3200`, `3100`, and `3000`, respectively. The Collector remains exclusively on the two existing backend/observability networks. Healthcare services remain isolated from host access and expose no additional ports.

## Workload and fault-control boundaries

`scripts/workload_generator.py` uses a seeded `random.Random`, deterministic synthetic patient identifiers, deterministic correlation IDs, bounded concurrency, a configured request rate, and a complete four-workflow distribution. It records request outcomes as observations but does not add workload or fault labels to application telemetry.

Fault configuration is a container-local JSON file at `/tmp/clinweave-fault.json` (configurable with `CLINWEAVE_FAULT_CONFIG`). The only control path is `docker compose exec <service> python -m services.simulated.common.fault_control ...`. The request middleware reads the file for non-health requests only. Latency is bounded to five seconds; failure probability is bounded to 0–1; and configuration duration is bounded to one hour. Expired files are removed automatically. Scenario cleanup also clears the file in `finally` blocks.

The three supported fault types are `latency`, always-on `http_503`, and probabilistic `intermittent` 503 responses. Fault details are not emitted as log fields, metric labels, span attributes, or trace events. The scenario runner stores ground truth separately from observations to avoid contaminating future analytical datasets.

Trace verification fetches actual Tempo trace payloads, extracts service names and span IDs, and verifies that each expected manifest edge is represented by a CLIENT span whose child is a SERVER span in the target service. The manifest is evaluation ground truth only; it is not treated as a telemetry-derived dependency graph.

## Research dataset collection boundary

`scripts/collect_dataset.py` runs one scenario at a time to prevent telemetry
windows from overlapping. It uses the scenario runner's actual UTC phase
boundaries, fault activation/clear timestamps, and run-scoped correlation IDs.
The workload seed remains deterministic, while the run scope makes correlation
IDs unique between runs. The collector queries Prometheus range data, retrieves
Tempo traces, and queries Loki by the workflow correlation IDs. Trace IDs found
in correlated log bodies are used for direct Tempo retrieval; a bounded Tempo
search is used when no log trace ID is available.

Each incident keeps four separate concerns: `raw_telemetry/` contains only
telemetry API responses; `observations/` contains workflow execution outcomes;
`ground_truth/` contains target and fault labels; and `metadata/` contains query,
ingestion, limit, and quality information. No fault label, scenario
configuration, or injected-failure identifier is copied into the observation
file intended for future analytical features. Missing data and incomplete
traces are retained and marked `partial`; they are never synthesized.

The output contract is documented in `docs/dataset-schema.md`. A campaign can
be resumed using stable scenario IDs; completed incidents are skipped without
re-running workloads or duplicating collection output.

## Offline graph and feature boundary

Checkpoint 1.6 adds `src/clinweave/graph/`, an offline NetworkX-based extractor.
It rebuilds span indexes independently for each Tempo trace and creates an edge
only when a CLIENT span's parent is the observed SERVER span in the target
service. The expected static manifest is never consulted during extraction.
Observed nodes remain in snapshots even when they have no measured edge in a
window.

Snapshots use configurable half-open UTC windows. Counter deltas identify
resets, span/log timestamps are aligned to the window, and unavailable values
carry false masks instead of fabricated zeros. Node features cover request and
error rates, latency statistics, trace/span counts, and log error frequency.
Edge features cover observed call count, CLIENT latency, and failure status when
available. Baseline-relative features use only the incident's earlier baseline
windows; recovery observations cannot influence them. Prometheus request/error
rates remain separate from SERVER-span-derived request/error rates. Counter
extraction brackets windows against the independent 5-second Prometheus scrape
and 10-second OTLP export clocks; sparse or unavailable measurements remain
masked, with per-feature provenance identifying Prometheus, Tempo SERVER spans,
or Loki. Ground-truth labels are exported separately for later supervised
evaluation, and no phase, target, fault, scenario, or run identifier is a model
feature.

## System boundaries

- **Backend and analytical engines:** Python package under `src/clinweave`; owns API boundaries, correlation, graph analysis, explanation, impact assessment, and recovery planning as they are implemented in later checkpoints.
- **Simulated healthcare services:** `services/simulated`; synthetic workflow handlers only. They must not depend on real hospital systems.
- **Observability configuration:** `observability`; local, reproducible configuration and schemas for synthetic telemetry.
- **Data and experiments:** `data_generation` and `experiments`; own scenario generation, evaluation runs, and reproducible experiment metadata.
- **Frontend boundary:** `frontend`; reserved for a future TypeScript/React client communicating through explicit backend APIs.
- **Artifacts and models:** `artifacts` and `models`; generated outputs only, excluded from source control by default.

No database, Kubernetes deployment, cloud infrastructure, production integration, ML, fault injection, fabricated telemetry, or clinical decision support is part of this checkpoint.
