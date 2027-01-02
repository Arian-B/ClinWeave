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

Checkpoint 1.7.3 refinement adds `clinweave.correlation_id` to the active
FastAPI server span. The value is synthetic request identity, not a metric
label or a model feature. Dataset collection searches Tempo independently for
each phase-assigned correlation ID using the pinned Tempo 2.6 `/api/search`
TraceQL interface (`span.clinweave.correlation_id`), then retrieves discovered
trace IDs in bounded batches. Loki-derived trace IDs remain a compatibility
supplement and are not required for Tempo discovery.

Telemetry query ranges are padded by a configurable, bounded interval (15
seconds by default) before and after the recorded phase. The original phase
timestamps remain the analytical boundaries. Returned logs are queried per
phase-assigned correlation ID, and returned traces are associated through the
span attribute or the exact phase log correlation mapping; padding is never
used to expand analytical feature windows.

The Python SDK uses bounded span/log batch queues and short export timeouts.
The Collector uses bounded Tempo/Loki sending queues and retry windows capped
at 30 seconds. Collection retries remain separately bounded by attempt count
and ingestion deadline. Missing modality coverage, discovery failures,
retrieval failures, truncation, and query boundaries are persisted in phase
quality metadata. The 100% log-and-trace acceptance policy is unchanged.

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

## Checkpoint 1.7 balanced campaign boundary

The balanced campaign planner defines a 7-service × 3-fault × 5-repetition
matrix. It assigns repetitions 1–3 to train, 4 to validation, and 5 to test
within every service/fault stratum, so all windows from one incident remain in
one partition. A seeded shuffle controls execution order without changing split
membership. Pilot campaign IDs are excluded from the final evaluation manifest.

`collect_dataset.py --full-campaign` executes the existing scenario runner and
telemetry collector sequentially. `--batch-size` bounds one invocation;
`--resume` loads the immutable planned order, skips completed incidents, and
persists progress after each result. Atomic campaign metadata updates make
interruption recoverable. Raw telemetry for a completed incident is never
re-executed or overwritten by resume. The summary records verified fault
activation/cleanup timestamps, workflow counts, phase telemetry coverage, and
scenario or collection failures.

Campaign labels and split metadata remain outside graph features. The graph
extractor receives only raw telemetry and observation artifacts. Counter
alignment is limited to the selected phase and its analysis cutoff, so a
boundary sample from a later phase or after the cutoff cannot enter a prior
snapshot. Missing values continue to use explicit masks.

## Offline graph and feature boundary

Checkpoint 1.6 adds `src/clinweave/graph/`, an offline NetworkX-based extractor.
It rebuilds span indexes independently for each Tempo trace and creates an edge
only when a CLIENT span's parent is the observed SERVER span in the target
service. The expected static manifest is never consulted during extraction.
Observed nodes remain in snapshots even when they have no measured edge in a
window.

At graph schema `1.7.3`, snapshots use configurable half-open UTC windows
constructed independently inside each actual phase boundary. Only complete
windows are emitted; residual phase durations and gaps between phases are
recorded in `graph_window_audit` and skipped. No transition window has a
`phase=None` label, and no snapshot mixes telemetry from different phases.
Each snapshot's causal `analysis_cutoff_utc` is clamped to that snapshot's
window end, even when a caller supplies a later phase-level cutoff.
Counter deltas identify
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
evaluation, and no phase, target, fault, severity, scenario, run identifier, or
ground-truth metadata is a model feature.

### Phase timing and fault safety

`scripts/run_scenario.py` records UTC phase boundaries for reporting and uses
`time.monotonic()` for execution deadlines. `run_workload()` retains its fixed,
seeded request count and schedule; when it completes early, the runner waits
for the remaining deadline instead of sending extra requests. Slow in-flight
requests are allowed to complete before the next phase, and a phase is marked
invalid if its overrun exceeds the configured bounded limit.

Fault activation uses the configured fault-active duration plus a bounded
expiration safety margin. This prevents activation or scheduling overhead from
ending a fault before the intended interval. Explicit container-local cleanup
still runs in `finally`; automatic expiration remains an independent safety
mechanism. Cleanup failures, incomplete phases and excessive overruns are
recorded as execution failures rather than accepted as valid incidents.

The revised graph output is written to `graph_dataset_1_7_3/` by default. It is
not a byte-compatible rewrite of `graph_dataset_1_7_2/`; raw telemetry, labels,
and prior graph outputs remain preserved.

## Checkpoint 1.7.2 telemetry reliability and campaign integrity

Collection separates `execution_status`, `telemetry_quality_status`, and
`dataset_eligible`. An execution can be complete while remaining ineligible
because correlation coverage is incomplete, a trace retrieval failed, a phase
is missing raw files, or a bounded query was truncated. The default acceptance
policy requires 100% Loki and Tempo correlation coverage, rejects truncation,
and permits at most three collection attempts. Thresholds and limits are
recorded in phase metadata and are configurable for a qualification run.

Tempo retrieval deduplicates discovered IDs, applies a configurable overall
limit, and fetches them in bounded batches. Loki and Tempo reports list missing
correlation IDs and truncated IDs explicitly. Retries stop at both the ingestion
deadline and `max_collection_attempts`; collection never retries indefinitely.
Coverage is calculated independently per phase, so telemetry from another phase
cannot satisfy the current phase.

Canonical raw phase files are immutable. `--recollect-partial` writes a new
timestamped attempt under `recollections/` for a completed execution with poor
telemetry; it never reruns the incident or overwrites canonical raw files.
Resume adopts completed execution artifacts even when telemetry is partial,
while incomplete scenario artifacts remain eligible for execution resumption.
Checkpoint 1.7 remains qualification-only. Final evaluation requires a fresh
campaign ID using the same seed-derived plan.

The balanced planner allocates four workload rates by seeded round-robin within
each split after deterministic ordering. Campaign metadata includes a rate audit
by split, service, fault, and service/fault stratum, reducing workload-rate
confounding without changing incident-level split membership.

Graph extraction remains offline and uses only actual Tempo CLIENT-to-SERVER
relationships. Observed isolated nodes are retained, incomplete incident
directories are reported instead of treated as valid empty graphs, and schema
`1.7.2` records phase-boundary provenance. Phase boundaries and fault labels are
offline ground truth only; they are never model features or assumed available to
live RCA. Counter samples remain limited to the phase and causal analysis
cutoff.

## System boundaries

## Phase 3.1 operational RCA boundary

`src/clinweave/rca/` provides a reusable inference boundary over causal graph
windows. `IncidentInferenceInput` contains only an externally supplied trigger,
an observation horizon, an operational incident identifier and graph windows.
It contains no target service, fault type, severity, phase, split or injection
metadata. `OperationalInputAdapter` accepts already encoded prepared steps or
normalizes existing `MLGraphSnapshot` records with the frozen training
statistics. `ReplayAdapter` is restricted to train and validation samples and
strips supervision before inference.

`OperationalRCAEngine` verifies the successor frozen registry before loading
either the GATv2-GRU checkpoints or the XGBoost comparator. It does not retrain,
refit normalization, inspect held-out samples or select a model from results.
The result contains seven ranked services, uncalibrated scores, model
provenance, analytical cutoff, telemetry masks/coverage and runtime. Partial
history is reported explicitly; missing measurements and observed edges are
never replaced or inferred. This checkpoint adds no API, frontend or recovery
execution path.

## Phase 3.2 explainable operational RCA

`src/clinweave/rca/explainability.py` explains an existing RCA result using
normalized baseline-versus-incident values, explicit availability, declared
feature modalities, bounded occlusion sensitivity and actual observed
caller-to-callee dependencies. Physical units are omitted unless verified raw
values or inverse-transformation metadata are supplied.

Occlusion operates on immutable in-memory copies and rebuilds values, masks
and observed-node availability consistently. It covers services, modalities,
incident windows and observed edges within the supplied analytical cutoff.
Signed score/rank changes are model sensitivity results, not causal proof or
calibrated probabilities. Dependency paths are reported only when their
directed edges are present in the causal graph; missing telemetry and empty
graphs remain explicit limitations. No labels, fault metadata, phase labels or
expected-topology edges are used.

## Phase 3.3 live incident-driven RCA

`LiveTelemetryCollector` reuses the existing Prometheus range query, generic
Loki stream query, Tempo independent discovery and bounded trace retrieval
helpers. It accepts an external UTC trigger and requests 20, 40 or 60 seconds
of observation, while querying up to three preceding 20-second windows for
historical context. Query padding is recorded as collection metadata only.

`build_live_input()` creates full 20-second windows from the actual telemetry
range, materializes the canonical seven services, preserves masked features
and observed trace edges, applies the frozen training normalizer, and passes
the resulting label-free input to the existing GATv2-GRU or XGBoost engine.
Each snapshot is filtered by its own window end and analytical cutoff; padded
observations cannot enter the feature sequence.

`LiveRCAResult` records collection latency separately from inference latency,
modality quality, bounded retry attempts, observed workflow correlation
evidence and actual dependency edges. Missing or delayed telemetry produces a
partial-quality result rather than fabricated measurements. The live path does
not consume target services, fault types, severity, phases, expected topology
or held-out data.

`scripts/live_rca.py` is the direct operational CLI. The separate
`scripts/smoke_live_rca.py` procedure can execute the existing scenario runner
for a synthetic controlled incident; fault activation, TTL expiration and
`finally` cleanup remain owned by that runner. Without `--execute`, it only
prints the commands and performs no infrastructure operation.

## Phase 3.4 workflow impact and blast radius

`src/clinweave/rca/impact.py` consumes a saved live RCA result and produces a
typed JSON impact report. Workflow outcomes are deduplicated by correlation ID;
gateway workflow operations provide request-level workflow identity, while
status and duration fields provide measured success, error and latency evidence.
Baseline deviations use only observations before the live incident trigger and
incident observations whose measured completion is inside the analytical
window.

Blast radius is reverse reachability from the selected RCA candidate over
observed caller-to-callee trace edges. A path is an inferred dependent-service
impact, never a measured failure. The expected topology manifest and fault
metadata are not read. Missing telemetry or unavailable edges produce explicit
limitations and set `actionable_rca` to false; reports do not turn incomplete
evidence into a confident impact claim.

`scripts/assess_workflow_impact.py` reads a saved live result and writes an
immutable report. Synthetic workflow criticality weights default to equal
values and are configurable for research comparisons. Optional scenario
observations are included only as a separate validation-only comparison.

Workflow latency is taken from the measured `duration_ms` field in the
structured gateway log evidence. If that field is absent, latency remains null
and the report records an explicit availability limitation. Validation-only
scenario comparisons are restricted to correlation IDs observed in the live
result and to request completion times inside the same half-open analytical
window; they do not replace live evidence or participate in RCA scoring.

## Phase 4.1 advisory recovery planning

`src/clinweave/recovery/` consumes only saved operational RCA and workflow
impact evidence. It derives deterministic investigation, remediation and
recovery-verification steps from measured service failures, synthetic workflow
criticality and observed caller-to-callee edges. For an observed caller->callee
edge, the callee is treated as a prerequisite for caller recovery. Cycles are
reported and resolved with stable inventory order; isolated or incomplete
graphs do not receive fabricated dependencies.

The planner is advisory-only. It emits no Docker or infrastructure commands.
Only an actionable candidate with measured failure evidence receives a
state-changing remediation recommendation, and every such step requires human
approval. Uncertain RCA or incomplete telemetry produces investigation-only
plans and avoids automatic restarts of healthy services.

## Phase 5.1 integrated API boundary

`clinweave.app` exposes versioned health/readiness, model, incident submission,
job-status and result endpoints. `IncidentAnalysisService` is the single
orchestration boundary: it invokes live telemetry collection, label-free RCA,
explanation, workflow impact and the advisory recovery planner in that order.
Jobs are bounded in-process background work with `queued`, `running`,
`completed`, `partial` and `failed` states. Reports are atomically written to
`artifacts/incident_reports/`, separate from campaign, model and telemetry
artifacts.

Incident requests contain only an operational trigger, supported horizon and
model choice. Replay uses a fixed catalog key for the preserved successful
incident; arbitrary paths, labels, fault settings and experiment partitions
are rejected. Local CORS is restricted to configured development origins.
Recovery steps remain advisory and require human approval; the API never
executes remediation commands. Held-out research data is not part of this
operational boundary.

- **Backend and analytical engines:** Python package under `src/clinweave`; owns API boundaries, correlation, graph analysis, explanation, impact assessment, and recovery planning as they are implemented in later checkpoints.
- **Simulated healthcare services:** `services/simulated`; synthetic workflow handlers only. They must not depend on real hospital systems.
- **Observability configuration:** `observability`; local, reproducible configuration and schemas for synthetic telemetry.
- **Data and experiments:** `data_generation` and `experiments`; own scenario generation, evaluation runs, and reproducible experiment metadata.
- **Frontend boundary:** `frontend`; reserved for a future TypeScript/React client communicating through explicit backend APIs.
- **Artifacts and models:** `artifacts` and `models`; generated outputs only, excluded from source control by default.

No database, Kubernetes deployment, cloud infrastructure, production integration,
ML, fabricated telemetry, or clinical decision support is part of this
checkpoint. The existing controlled synthetic fault mechanism is retained but
is not expanded here.
