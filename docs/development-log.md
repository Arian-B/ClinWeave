# Development Log

## Checkpoint 1.1 — Project Foundation

Completed:

- Added project purpose, scope, safety, reproducibility, and workflow guidance in `AGENTS.md`.
- Added a concise project README and Python `pyproject.toml` targeting Python 3.11–3.12.
- Added `.gitignore` and `.editorconfig` for Python, future Node.js work, IDE files, environments, secrets, generated data, artifacts, and temporary files.
- Created the modular project directories for the backend, simulated services, observability, data generation, experiments, tests, frontend, documentation, artifacts, and models.
- Implemented the minimal FastAPI application and `/health` endpoint.
- Added one automated health endpoint test.
- Documented the planned architecture and its distinction from the currently implemented foundation.

Not performed by design:

- No dependencies were installed.
- Python source compilation completed with `python3 -m py_compile`. The smoke test was attempted with `python3 -m pytest` but could not run because `pytest` is not installed; no dependencies were installed by this checkpoint.
- No Docker containers or other infrastructure were started.
- No Git commits, pushes, remotes, or repository configuration were created.
- No machine-learning models, hospital services, observability stack, database, or frontend were implemented.

Outstanding decisions:

- Select the telemetry formats and collection approach for synthetic metrics, logs, and traces.
- Define the incident-session and temporal dependency-graph schemas.
- Select graph-learning and explanation techniques after the research evaluation criteria are agreed.
- Decide whether the future frontend is developed in this repository or a separate workspace.

## Checkpoint 1.2 — Synthetic Hospital Microservices Testbed

Completed:

- Added seven independently runnable FastAPI service modules under `services/simulated/`.
- Added shared Pydantic request and response contracts, application factory, HTTPX client, timeout configuration, correlation-ID propagation, standardized error responses, and structured JSON request logging with UTC timestamps.
- Implemented the dependency topology and four gateway workflows: patient registration, laboratory request, pharmacy request, and billing.
- Implemented deterministic synthetic record IDs without adding a database.
- Added `Dockerfile`, `.dockerignore`, and `compose.yaml` with a dedicated internal Docker network, service discovery, health checks, and gateway-only host publishing on `127.0.0.1:8100`.
- Added `expected_dependency_manifest.json` as a static evaluation reference distinct from any future telemetry-derived graph.
- Added unit tests for orchestration, identifier validation, correlation propagation, and downstream failures.
- Added `scripts/smoke_testbed.py` for the actual running Docker deployment.
- Updated README and architecture documentation with endpoints and deployment behavior.

Verification status:

- All new Python source files compiled with system `python3 -m py_compile`.
- Automated tests could not execute because system Python has no FastAPI or pytest, and the existing `.venv` is a Windows executable environment that cannot run from this WSL shell.
- Docker Compose config validation could not execute because Docker Desktop WSL integration is unavailable in this shell.
- No Docker image was built and no container was started, per checkpoint constraints.
- No host dependencies were installed; deployment smoke testing requires the user to start Docker Compose.

Known limitations:

- `records-store` is a deterministic stateless responder, not a persistent database.
- The testbed emits structured application logs but does not collect or export metrics, traces, or fabricated telemetry.
- Authorization is a synthetic format check, not real identity or access control.
- Workflow responses indicate accepted synthetic work; they do not represent clinical, financial, or operational decisions.

## Checkpoint 1.3 — Multimodal Observability

Implemented:

- Added pinned OpenTelemetry Python API, SDK, OTLP/gRPC exporter, FastAPI instrumentation, and HTTPX instrumentation dependencies.
- Added optional per-process telemetry initialization with graceful disablement when the collector is unavailable or telemetry is not configured.
- Instrumented all seven services with distributed traces, bounded request/error counters, request-duration histograms, and OTLP structured application logs.
- Preserved request correlation IDs and included trace/span IDs in structured application logs where available.
- Excluded routine `/health` requests from analytical telemetry.
- Added pinned OpenTelemetry Collector Contrib, Prometheus, Tempo, Loki, and Grafana services with lightweight local configurations.
- Added Grafana data-source provisioning and a service observability dashboard.
- Kept healthcare services on the isolated backend network; only the collector bridges into the observability network.
- Added `scripts/smoke_observability.py` for workflow generation and bounded Prometheus, Tempo, and Loki ingestion checks.
- Added configuration-focused automated tests.

Verification status:

- No host packages were installed.
- No Docker images were built and no containers were started.
- Python AST/bytecode compilation and JSON dashboard validation passed.
- `docker compose config --quiet` passed without starting containers.
- Automated pytest execution was attempted but system Python does not have pytest installed.
- Runtime exporter and query API validation requires the user to deploy the Compose stack.

Known limitations:

- The stack uses local filesystem storage and short retention suitable for a development laptop, not production durability.
- The smoke script verifies ingestion through query APIs but does not assert a particular trace topology or dashboard rendering.
- Exact OTLP-to-Loki resource-attribute indexing behavior depends on the pinned Loki and Collector runtime combination; the smoke script queries log content rather than requiring a service label.
- Telemetry is deliberately operational instrumentation only; no telemetry-derived graph, fault injection, ML, or clinical decision support is implemented.

## Compose networking correction

- Preserved `clinweave-net` as the isolated internal backend network.
- Added the standard bridge network `clinweave-ingress`.
- Attached only `gateway` to both networks while retaining `127.0.0.1:8100:8000`.
- Kept `auth`, `ehr`, `lab`, `pharmacy`, `billing`, and `records-store` exclusively on `clinweave-net`.
- No Python code, service dependency, container, commit, or push was changed or started for this correction.

## Observability port publication correction

- Added the non-internal bridge network `clinweave-observability-ingress`.
- Attached Prometheus, Tempo, Loki, and Grafana to both `clinweave-observability` and `clinweave-observability-ingress`.
- Preserved localhost-only mappings `127.0.0.1:9090:9090`, `127.0.0.1:3200:3200`, `127.0.0.1:3100:3100`, and `127.0.0.1:3000:3000`.
- Kept the OpenTelemetry Collector and healthcare services on their existing networks and preserved the gateway ingress configuration.
- No Python code, telemetry configuration, volumes, containers, commits, or pushes were changed or started.

## Loki smoke-query correction

- Replaced the invalid empty LogQL selector with `{service_name=~".+"}`.
- Filtered Loki results by the smoke test's unique correlation ID, which is present in the exported JSON application log body.
- Made Loki HTTP 400 query errors fail immediately instead of being retried as ingestion delays.
- Reviewed the Grafana dashboard; it contains Prometheus targets only and no invalid Loki query.

## Checkpoint 1.4 — Reproducible Workload Generation and Controlled Fault Injection

Implemented:

- Strengthened Tempo verification to fetch actual traces and validate CLIENT-to-SERVER parent-child relationships for every dependency edge in the static evaluation manifest.
- Added `scripts/workload_generator.py` with seeded workflow selection, configurable request rate, duration, complete workflow distribution, bounded concurrency, and deterministic synthetic request identifiers.
- Added container-local fault configuration and `docker compose exec` control commands for bounded latency, HTTP 503, and intermittent 503 scenarios.
- Added automatic fault expiration, safe limits, and `finally` cleanup in the scenario runner.
- Added `scripts/run_scenario.py` with baseline, fault-active, recovery, dry-run, target service, severity, phase duration, request rate, and seed controls.
- Added separate ground-truth incident manifests and observed workflow result artifacts under `artifacts/scenarios/`.
- Kept fault labels out of normal application logs, metrics, and traces.
- Added tests for workload configuration/reproducibility, fault activation/expiration/cleanup, trace relationships, and experiment metadata separation.

Verification status:

- No live workload or fault experiment was executed.
- No containers were started and no host dependencies were installed.
- Python compilation, JSON validation, and Compose configuration rendering passed.
- Automated pytest execution was not run because host pytest/dependencies were intentionally not installed.

Checkpoint 1.4 runtime regression correction:

- Fixed the shared request middleware so health requests, inactive or expired faults, latency-only faults, and non-selected intermittent requests continue through `call_next`.
- Preserved HTTP 503 fault short-circuiting, correlation-ID response propagation, telemetry recording, structured request logging, and health-check telemetry exclusion.
- Added regression coverage for healthy requests, health checks during active faults, latency faults, injected HTTP 503 responses, non-failing intermittent requests, and expired faults using the Compose fault configuration mechanism.

Known limitations:

- The workload generator schedules requests at a target rate but does not provide closed-loop load control.
- Fault injection is process-local to the selected container and is intended only for synthetic development experiments.
- Scenario results are observations for future research evaluation, not analytical conclusions or clinical outcomes.

## Checkpoint 1.5 — Research Dataset Collection Pipeline

Implemented:

- Added run-scoped, deterministic correlation IDs to the seeded workload generator.
- Extended scenario observations with actual UTC phase boundaries and ground-truth execution timestamps for fault activation and cleanup.
- Added `scripts/dataset_collection.py` for bounded Prometheus range queries, Loki correlation-ID queries, Tempo trace retrieval, log-to-trace correlation, query limits, ingestion polling, and explicit missing/incomplete telemetry quality states.
- Added `scripts/collect_dataset.py` for dry-run planning, a three-incident pilot campaign, sequential execution, and resumable completed-run detection.
- Separated raw telemetry, workflow observations, collection metadata, data-quality reports, and ground-truth incident manifests per incident.
- Added `docs/dataset-schema.md` and documented collection commands and limitations in the README and architecture record.
- Added automated tests for run-scoped reproducibility, telemetry query windows/correlation, bounded collection metadata, and incomplete-data quality reporting.

Not performed by design:

- No full dataset campaign was generated.
- No containers were started and no dependencies were installed.
- No ML models or analytical feature extraction were implemented.

## Checkpoint 1.6 — Offline Temporal Dependency Graph Construction and Feature Engineering

Implemented:

- Added `src/clinweave/graph/` for offline telemetry parsing, per-request coverage auditing, trace-local dependency extraction, counter-reset handling, temporal snapshots, masked features, and baseline-relative comparisons.
- Added `scripts/build_graph_dataset.py` to process existing pilot artifacts without contacting live telemetry services or generating incidents.
- Added separate graph snapshots, feature schema, supervised labels, and extraction-quality reports designed for later PyTorch Geometric conversion.
- Added tests for edge direction, half-open timestamp boundaries, counter resets, missing measurements, cross-trace isolation, coverage auditing, and label leakage.
- Added NetworkX as a runtime dependency in `pyproject.toml`; dependencies were not installed in this checkpoint.

Known limitations:

- Feature extraction uses available Prometheus counters, Tempo spans, and structured Loki logs; it does not infer absent measurements or repair incomplete traces.
- Span and log latency statistics describe observed synthetic telemetry and may include multiple service-level observations for one workflow.
- The output is a NetworkX-compatible JSON representation, not yet a PyTorch Geometric data object or trained model dataset.

## Checkpoint 1.6 feature-audit refinement

Audit of pilot-001 raw telemetry found that Prometheus samples were 5 seconds
apart while the services exported OTLP metrics every 10 seconds. The previous
extractor selected only samples strictly inside each half-open graph window;
windows ending just before an export therefore produced observed zero counter
deltas despite SERVER spans in the same window. It also left error rates null
when healthy services had no sparse `clinweave_http_errors_total` series.

Refinements:

- Counter deltas now use nearest boundary samples with a one-second alignment
  tolerance, retain reset/insufficient-sample states, and aggregate each
  Prometheus label series before service-level totals.
- Error rates use actual error-counter deltas when present and an explicit zero
  only when an observed request counter supports the absent-error-series
  interpretation. Other missing values remain masked.
- Separate `server_span_request_rate` and `server_span_error_rate` features are
  derived from observed Tempo SERVER spans, with per-feature provenance; they
  never replace Prometheus features silently.
- Baseline-relative features are now causal: each snapshot sees only prior
  baseline observations, and the first baseline snapshot has masked relative
  features rather than a summary computed from future baseline windows.
- Added regression tests for healthy zero-error traffic, nonzero traffic,
  injected failures, sparse sampling, span-derived rates, and causal baselines.

The current 20-second window option was evaluated against the 5-second scrape
interval and 10-second export interval; it provides multiple scrape points per
window but can still expose export lag, so provenance and masks remain required.
Across the three existing pilot incidents, the offline audit produced 18
10-second snapshots per incident and 9 20-second snapshots per incident. At
20 seconds, Prometheus request-rate coverage was 189/189 node-snapshots,
Prometheus error-rate coverage was 186/189, and SERVER-span request-rate
coverage was 188/189. The three masked Prometheus error-rate cases remain
explicitly unavailable rather than being replaced with zero. These counts are
an audit of the existing raw artifacts; no new incident or persistent dataset
was generated.
Raw pilot telemetry and ground-truth label files were not modified.
