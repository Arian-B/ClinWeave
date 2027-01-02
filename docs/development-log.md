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

## Checkpoint 1.7 — Balanced Research Experiment Campaign

Implemented:

- Added `scripts/balanced_campaign.py` with a deterministic 105-incident
  matrix, seeded execution order, varied workload rates, fault-specific
  severities, and stable run/scenario identifiers.
- Extended `scripts/collect_dataset.py` with `--full-campaign`, bounded
  `--batch-size`, dry-run planning, resumable progress, atomic campaign
  metadata, and safe interruption handling.
- Added incident-level train/validation/test stratification with 3/1/1
  repetitions per service/fault pair and explicit pilot exclusion.
- Added campaign summaries auditing verified fault activation/cleanup,
  workload counts, telemetry coverage, collection quality, and scenario
  failures while retaining labels and configuration outside analytical data.
- Added cutoff-aware graph counter extraction and regression tests preventing
  later-phase or post-cutoff samples from entering earlier snapshots.

Not performed by design:

- The 105-incident campaign was not executed.
- No containers were started, dependencies installed, ML models trained, or
  commits/pushes created.

## Checkpoint 1.7.2 — Telemetry Reliability and Campaign Integrity

Implemented:

- Added deduplicated, bounded Tempo trace retrieval with configurable limits,
  batch sizes, explicit selected/collected counts, failed IDs, and truncation
  reports.
- Added per-phase correlation-ID coverage audits for Loki and Tempo, bounded
  ingestion attempts, configurable acceptance thresholds, and separate
  execution, telemetry-quality, and dataset-eligibility states.
- Made canonical raw telemetry immutable and added recollection attempts for
  completed executions with ineligible telemetry. Resume adopts complete
  executions without rewriting raw artifacts; incomplete executions remain
  resumable.
- Kept Checkpoint 1.7 qualification-only and added a campaign-purpose guard
  requiring a fresh campaign ID for final collection.
- Added seeded per-split workload-rate allocation and rate audits by split,
  service, fault, and service/fault stratum to reduce configuration confounding.
- Hardened offline graph dataset processing for incomplete scenario directories,
  preserved actual trace-derived edge direction and isolated nodes, and recorded
  `1.7.2` schema and offline-ground-truth/causal-cutoff provenance.
- Added `.gitattributes` consistent with `.editorconfig` without mass
  renormalizing existing files, plus regression tests for >100 Tempo IDs,
  truncation, missing correlations, bounded retries, immutable raw artifacts,
  rate allocation, and incomplete scenario inputs.

Acceptance policy:

- Default minimum Loki and Tempo correlation coverage is 100% per phase.
- Truncation is rejected by default and is always reported when enabled.
- Collection attempts are bounded at three by default and also constrained by
  the ingestion wait deadline.
- `dataset_eligible` requires complete scenario phase boundaries, complete
  accepted telemetry for every phase, and no missing raw signal directory.

Not performed by design:

- Existing raw artifacts were not modified, no live experiments or containers
  were run, no host dependencies were installed, and no commits or pushes were
  made.

Known limitations:

- The collector can only retrieve trace IDs exposed by correlated Loki bodies
  (or the bounded Tempo search fallback); telemetry absent from both APIs is
  reported as missing rather than reconstructed.
- Recollection attempts are stored separately and require an explicit resume
  invocation; they do not automatically replace a canonical ineligible record.
- Workload-rate balancing is a deterministic allocation audit, not a guarantee
  that realized request counts are equal when the host or downstream services
  are saturated.

## Checkpoint 1.7.3 — Telemetry refinement

Implemented after the read-only qualification audit:

- Added `clinweave.correlation_id` to active FastAPI server spans while
  preserving the existing HTTP correlation header propagation and optional
  telemetry behavior.
- Made Tempo discovery independent of Loki using the pinned Tempo 2.6
  `/api/search` TraceQL span-attribute query. Loki-derived trace IDs remain a
  bounded compatibility supplement.
- Added configurable telemetry-only query padding (`--query-padding-seconds`,
  default 15 seconds). Original phase boundaries and phase-assigned
  correlation IDs remain authoritative for analytical isolation.
- Added per-modality coverage, independent Tempo discovery failures, padded
  query boundaries, and strict missing-ID reporting to collection metadata.
- Added bounded SDK batching/export timeouts and bounded Collector sending
  queues/retry windows for Tempo and Loki.
- Added regression tests for independent Tempo discovery, partial Loki results,
  span correlation attachment, and telemetry-only query padding.

Not performed by design:

- Existing raw artifacts were not modified.
- Graph window construction and campaign rate allocation were not changed.
- No containers, campaigns, host installations, commits, or pushes were run.

Compatibility note: Tempo 2.6's search API accepts the TraceQL form
`{ span.clinweave.correlation_id = "<id>" }`; the implementation records
search failures rather than treating an unsupported query as complete. The
100% log-and-trace acceptance policy remains unchanged.

## Checkpoint 1.7.3 — Graph integrity and workload allocation refinement

Implemented:

- Replaced scenario-wide graph cursor advancement with independent
  phase-contained window construction.
- Emit only complete windows. Residual phase durations and inter-phase gaps are
  recorded in `graph_window_audit` and skipped without fabricated timestamps or
  transition snapshots.
- Restricted span, log and metric extraction to the selected phase and causal
  analysis cutoff. Observed directed edges, isolated nodes, masks, provenance
  and causal baseline-relative features remain unchanged.
- Bumped the graph output schema to `1.7.3`; the builder now defaults to a new
  `graph_dataset_1_7_3/` directory, preserving prior `1.7.2` outputs.
- Replaced split-only rate assignment with seeded cyclic assignment per
  service/fault stratum. Each five-repetition stratum contains 0.5, 1.0, 1.5
  and 2.0 requests/second, with one deterministic duplicate; split totals stay
  within one incident of each other per rate.
- Existing campaign manifests are still loaded unchanged on resume. The new
  allocation applies only when a new plan is created.
- Added regression tests for phase containment, residual/gap auditing,
  feature-label isolation, stable rate allocation, reproducibility and split
  balance.

Validation scope:

- Existing raw telemetry and graph outputs were not modified.
- No live campaigns, containers, installations, commits or pushes were run.

## Checkpoint 1.7.3 — Phase timing correction

Implemented the timing correction identified by the qualification audit:

- `run_phase()` now uses monotonic deadlines and waits for early workload
  completion instead of ending phases at the last scheduled request.
- Request count, seeded workflow selection, concurrency and scheduling remain
  unchanged; no extra requests are generated solely to fill time.
- Phase observations record configured duration, monotonic elapsed duration,
  deviation, workload activity bounds, deadline wait, overrun and explicit
  invalid-phase errors.
- Slow in-flight requests are allowed to complete before the next phase. A
  configurable bounded overrun threshold marks the phase invalid when exceeded.
- Fault activation receives a bounded expiration safety margin, while explicit
  cleanup remains in `finally` and automatic container-local expiration remains
  independent.
- Graph snapshot cutoffs are clamped to each snapshot's own window end, rather
  than only to the enclosing phase end.
- Existing raw artifacts and campaign manifests were not modified.

Validation was limited to local automated tests. No containers, live campaigns,
installations, commits or pushes were run.

## Checkpoint 1.7.3 — Final qualification audit and trace deduplication

The five-incident qualification artifacts were audited without modification.
All 1,080 workflow correlation IDs had unique request observations, complete
log/trace coverage, verified fault activation and cleanup, and matching raw
artifact hashes. Auth-intermittent-r04 and pharmacy-latency-r03 each produced
eight, rather than nine, 20-second snapshots because their recovery phases had
UTC durations of 59.992290 seconds and 59.999646 seconds respectively. Their
recorded monotonic durations were 60.000 seconds, so the graph builder's
phase-contained floor was correct; the small discrepancy is between the
monotonic deadline clock and separately sampled UTC wall time, not a reason to
fabricate a third window.

The reported 1,153 Tempo payloads included 73 duplicate payloads: equivalent
31- and 32-character hexadecimal trace-ID representations with identical
responses. Collection and graph loading now canonicalize hexadecimal trace IDs
and deduplicate them, while retaining the raw payloads and reporting duplicate
counts. Regression tests cover both collection and graph extraction. Existing
qualification raw artifacts and graph outputs were not rewritten; affected
graph outputs must be rebuilt into a new directory before use.

No live services, campaigns, installations, commits or pushes were run for
this audit.

## Checkpoint 1.7.3 — UTC phase-duration guard

Added a minimal timing refinement to `run_phase()`. A phase must now satisfy
both its monotonic deadline and its recorded UTC elapsed duration. When the
monotonic deadline is reached but the UTC clock is marginally behind, the
runner waits on real time until both clocks meet the configured duration. This
UTC guard is capped by `max_phase_overrun_seconds`; if the UTC duration remains
short, the phase is explicitly marked invalid with no fabricated timestamp.

Phase observations now record `actual_elapsed_utc_seconds`,
`utc_duration_deviation_seconds`, and `utc_guard_wait_seconds`. Deterministic
request scheduling, request counts, fault TTL margins, cleanup behavior and
canonical Tempo trace-ID deduplication are unchanged. Added regression tests
cover a small UTC discrepancy and an unresolvable UTC shortfall.

No historical artifacts, containers, live campaigns, installations, commits or
pushes were modified or run.

## Checkpoint 1.7.4R — Interruption-safe campaign recovery

Added staged, immutable campaign attempts under
`<campaign>/attempts/<scenario-id>/<attempt-id>/`. Retries preserve the
logical scenario ID, planned seed, workload rate, fault parameters and split,
but receive a fresh attempt run ID and correlation namespace. Failed and
interrupted attempts are retained with attempt metadata and raw-artifact
hashes; only execution-complete, telemetry-complete, hash-verified attempts
are atomically promoted to the existing `scenarios/<scenario-id>/` layout.

Existing eligible canonical scenarios are never replaced. A non-eligible
legacy canonical directory is archived before retry. Temporary campaign
manifests are retained as evidence and are never automatically promoted.
Resume now reports pending retry/unexecuted actions in dry-run mode and halts
after a bounded number of consecutive failures. The original plan, execution
order, seed and split manifest are loaded unchanged.

No final campaign artifacts were modified, and no containers, installations,
live campaigns, commits or pushes were performed for this implementation.

## Checkpoint 2.1E — Final ML dataset integrity and preparation

Added `scripts/audit_ml_dataset.py` as a read-only final-campaign gate. It
validates the canonical 105-incident plan, strict 63/21/21 incident split,
raw telemetry SHA-256 hashes, complete collection quality, unique scopes,
fault cleanup, seven-service graph schema, exactly nine chronological
phase-contained snapshots per incident and causal snapshot cutoffs. Pilot,
qualification, failed-attempt and unexpected scenario directories are excluded
by the canonical plan/set checks. The report contains aggregate counts and
issue locations, not feature or label values.

Added `scripts/prepare_ml_dataset.py`, which reuses the existing graph loader,
causal sample builder, leakage audit, training-baseline normalizer and numeric
encoder. It requires a successful integrity audit, creates 20/40/60-second
samples, fits statistics only once on deduplicated training baselines, reloads
the frozen statistics before encoding all partitions, and writes 189/63/63
model samples. Numeric arrays, sequence metadata and supervised labels are
stored separately. Existing output paths and staging paths are rejected;
source telemetry and graph artifacts are never rewritten.

Added synthetic 105-incident integration fixtures covering successful
preparation, incomplete campaigns, hash mismatches, temporal violations,
train-only normalization and exclusion of attempt artifacts. Current local
validation was limited to dependency-free Python compilation and
`git diff --check`; the environment did not provide pytest, so the new pytest
suite was not executed here. No final-campaign audit or conversion was run as
part of this implementation.

## Checkpoint 2.1E — Windows staging promotion refinement

Investigated the Windows `[WinError 5]` failure while moving the completed ML
staging directory. Serialization already uses closed file-writing contexts;
the confirmed defect was the unbounded overwrite-capable `Path.replace()`
promotion with no recovery command for a complete `.tmp` tree. Replaced it
with validated, no-overwrite `Path.rename()` promotion and bounded retries for
transient Windows sharing/access locks. Existing destinations and incomplete
staging trees are rejected without deleting or altering staging.

Added `--finalize-staging`, which validates an already serialized staging
directory and its source-manifest provenance hashes before promoting it without
recomputing samples. Added regression coverage for transient promotion locks,
existing destinations, incomplete staging, and successful staging recovery.

No final dataset artifacts were modified, and no dependencies, containers,
experiments, commits or pushes were used.

## Checkpoint 2.2B — Statistical and graph RCA baselines

Added `src/clinweave/ml/baselines.py` with deterministic uniform-random,
masked statistical and trace-edge graph RCA baselines. Statistical evidence
uses selected baseline-delta channels without double-counting raw and ratio
variants. Missing telemetry contributes no evidence. Graph propagation follows
actual caller-to-callee edge direction and propagates downstream evidence
upstream while preserving isolated nodes and changing/empty topology.

Added `scripts/run_baselines.py`, which reads only train and validation
prepared samples, supports bounded incident runs, evaluates horizons
independently and refuses output overwrites or test access. Empirical results
reuse `EvaluationResult`; theoretical random chance is serialized separately.
Added synthetic tests for masking, downstream propagation, isolated nodes,
empty/dynamic graphs, determinism and label isolation.

No raw artifacts, prepared datasets, collection code, Docker services or ML
packages were modified or executed.

## Checkpoint 2.2C — XGBoost RCA ranking baseline

Added `src/clinweave/ml/xgb_baseline.py` with dependency-lazy XGBRanker
integration. It constructs fixed-dimensional, mask-aware candidate rows for
seven services, groups rows by incident and horizon, trains independent
20/40/60-second pairwise models, performs deterministic grouped
cross-validation within training, and supports model save/reload inference.

Added `scripts/run_xgb_baseline.py` with bounded smoke and full
train/validation-only execution modes. Outputs include model files, feature
schema, selected hyperparameters, provenance, runtime measurements, grouped-CV
records and horizon-specific evaluation results. The held-out test split is
never loaded. Added synthetic tests for feature dimensions, missing masks,
group construction, label isolation, chronology, deterministic extraction and
optional model serialization/inference.

No XGBoost training, dataset modification, dependency installation or live
infrastructure operation was performed.

## Checkpoint 2.3A — Temporal graph tensor preparation

Added the optional `src/clinweave/ml/tensor_adapter.py` boundary and
`scripts/smoke_tensor_adapter.py`. The adapter converts validated causal
samples into per-time-step PyG graphs with `[7,60]` node tensors, `[7]`
observed-node masks, dynamic `[2,E_t]` edge indices and `[E_t,6]` edge
attributes. It preserves caller-to-callee direction, empty edge sets,
isolated nodes, missing-value masks and variable baseline history.

Temporal collation uses explicit `[batch,time]` padding masks and PyG batch
offsets; padded steps are distinct from missing service observations. Labels
and metadata remain outside model tensors. Added tests for dimensions,
variable-length padding, batch isolation, chronology, masks, empty graphs and
label leakage. The previously uncommitted `evaluation.py` change was
preserved; its shared validator now supplies strict temporal checks to this
adapter as well as the XGBoost adapter.

No tensor model, training, package installation, dataset modification or
infrastructure operation was performed.

## Checkpoint 2.3B — Edge-aware GATv2-GRU RCA model

Added the optional `src/clinweave/ml/gat_gru.py` model boundary. It consumes
the existing PyG temporal batch, uses actual dynamic caller-to-callee edges and
six edge attributes in an edge-aware GATv2 spatial step, preserves isolated
nodes with residual projections, and applies one shared GRU per service with
packed variable-length sequences. The scoring head returns seven finite raw
logits in canonical inventory order. Reverse-edge, spatial, temporal and
feature-modality switches are explicit ablation settings; no self-loops or
expected-topology edges are fabricated.

Added synthetic model regression tests and `scripts/smoke_gat_gru.py` for
forward/backward shape, gradient, empty-edge, padding, batch-isolation,
deterministic evaluation and label/metadata isolation checks. PyTorch and
PyTorch Geometric remain lazy optional imports, and no final dataset, test
partition, model training, dependency installation or infrastructure was used.

## Checkpoint 2.4 — Reproducible GATv2-GRU training pipeline

Added `src/clinweave/ml/training.py` and `scripts/run_gat_gru.py`. The pipeline
trains independent 20-, 40- and 60-second models with cross-entropy, AdamW,
gradient clipping, bounded deterministic CPU execution and fixed batch order.
Three incident-grouped folds are created exclusively from training incidents;
selection uses mean fold MRR over three documented non-Cartesian configurations
and refitting uses the median fold early-stopping epoch.

Added safe CPU state-dictionary checkpoint loading, horizon-specific inference,
fold/history/configuration serialization, shared train/validation evaluation,
parameter-count and runtime metadata, no-overwrite output handling and
incomplete staging evidence. Added synthetic regression coverage for fold
isolation, training, early stopping, label separation, checkpoint reload,
inference, non-finite loss rejection and held-out test access. Aliased the
tensor-adapter test import of `TestDataAccessError` to remove its pytest
collection warning.

No final dataset training, held-out test access, dependency installation,
container operation, artifact modification or prior-result modification was
performed.

## Checkpoint 2.4 fold-allocation correction

Corrected incident-grouped CV allocation so sparse service/fault strata share a
deterministic global fold cursor rather than restarting at fold zero for each
stratum. This prevents singleton strata from concentrating in one validation
fold and avoids empty training folds. Added regression coverage for sparse and
imbalanced strata, invalid fold counts, and the planned 63-incident/
21-stratum distribution, which yields three validation folds of 21 incidents
and training folds of 42 incidents. Aliased the training test's imported
`TestDataAccessError` to avoid pytest collection warnings.

## Checkpoint 2.2C — Temporal and fixture regression correction

Strengthened the shared prepared-sample temporal validator to reject duplicate,
out-of-order and overlapping windows, invalid per-step bounds, observations
after the sample cutoff, and baseline/incident windows crossing the operational
trigger. Updated the XGBoost adapter to reuse this validation. Corrected the
synthetic tests to pass observed-node masks explicitly and to build valid
20/40/60-second training samples for optional model save/reload coverage.

No production ranking algorithm, prepared artifact, baseline result, Docker
service or dependency was changed.

## Checkpoint 2.2A — Unified ML evaluation framework

Added the dependency-free `src/clinweave/ml/evaluation.py` boundary for the
prepared `2.1E-1` dataset. It validates prepared manifests, canonical service
inventory, dimensions, masks, dynamic edges, chronology, causal cutoffs,
sample identity, partition membership and separate label alignment. Test data
requires explicit authorization and was not read during this checkpoint.

Added canonical seven-score RCA outputs with deterministic inventory-order tie
handling, horizon-specific incident-aware metrics, per-service metrics and
versioned JSON evaluation-result serialization. Added synthetic regression
tests for ranking, ties, malformed records, missing labels, partition/test
access controls, metric correctness and serialization.

Added `requirements-ml-cpu.txt` as a separate optional environment record for
the locally verified CPU stack (`torch==2.15.0+cpu`, `torch-geometric==2.8.1`,
`numpy==2.5.5`, `scipy==1.18.1`, `scikit-learn==1.10.0`,
`xgboost==3.5.0`) with the explicit PyTorch CPU package index. Healthcare
service dependencies and Docker configuration were unchanged. No packages,
models, final test data, containers or experiments were used.

## Checkpoint 2.5A — Development evaluation audit and stronger graph comparator

Added `scripts/audit_ml_experiments.py`, a read-only development audit for the
existing Checkpoint 2.2B, 2.2C and 2.4 train/validation artifacts. It verifies
shared final-campaign provenance, 63/21 incident counts at each horizon,
GATv2-GRU fold disjointness and coverage, completion metadata, test-access
flags, and the XGBoost feature-name policy. The report includes aggregate
per-service metrics, train/validation generalization gaps, GATv2-GRU
convergence summaries, and the observed gateway preference. Historical
artifacts contain aggregate metrics but no per-incident predictions, so paired
incident analysis is reported as unavailable. An optional bounded `--recompute`
mode can run existing models against train and validation only; it never opens
the held-out test split.

Added `DependencyAwareBaseline` as a separate comparator while preserving the
original `GraphBaseline` and its historical results. The new score combines
masked local statistical evidence with capped, degree-normalized corroboration
from anomalous callers into a candidate callee. It uses only actual dynamic
trace edges, does not accumulate downstream evidence into gateways, supports
empty/dynamic graphs and isolated nodes, and keeps configuration/labels out of
model inputs. `scripts/run_baselines.py` exposes it only through the explicit
`--include-dependency-aware` option.

Added regression tests for gateway-bias control, degree normalization and cap
behavior, dynamic topology, label isolation, artifact auditing and leaky
feature-name rejection. The existing raw telemetry, prepared dataset,
baseline results, XGBoost models and GATv2-GRU models were not modified.

## Checkpoint 2.5B — controlled architecture and telemetry ablations

The recomputed Checkpoint 2.5A audit was verified before implementation. Its
30 saved-model train/validation/horizon records matched the stored aggregate
metrics exactly for all reported metrics; no substantive discrepancy was
found, and the audit reported no held-out test access.

Added `src/clinweave/ml/ablations.py` with seven explicit ablation variants.
Feature removal is driven by the declared feature names in `contracts.py`,
including baseline-derived channels. Excluded values and masks are cleared in
memory, observed-node availability is recomputed when a modality is removed,
and trace-free variants remove actual observed topology without consulting the
expected dependency manifest. Labels, IDs and timestamps remain unchanged
sidecar metadata.

Added `train_fixed_horizon` to `training.py` and
`scripts/run_ablations.py`. The runner retrains all variants with the frozen
per-horizon Checkpoint 2.4 selected settings and refit epoch budgets, uses
sorted deterministic train/validation batches, writes aggregate and paired
predictions, and preserves source hashes and incomplete staging evidence. It
rejects existing output directories and never opens the held-out test split.
The fixed settings measure matched component contribution rather than
variant-specific optimization. The GATv2-only control uses the final causal
step but still receives historical baseline context through the sequence and
features.

Added focused regression coverage in `tests/test_ml_ablations.py` for schema
modality mapping, mask/availability handling, topology removal, edge-attribute
removal, explicit architecture switches, metadata isolation and deterministic
transforms. No ML package installation, full training, test access, raw or
prepared-artifact modification, container operation, commit or push was
performed.

## Checkpoint 2.5B-R — deterministic final refit correction

The reproducibility audit identified a protocol divergence: the original
standalone final refit inherited PyTorch's global RNG state after CV, while
the ablation runner reset its state before fixed training. Added the shared
`final_refit_horizon` entry point in `src/clinweave/ml/training.py` and routed
both normal final refits and ablations through it. The entry point resets
Python, NumPy and PyTorch RNGs immediately before model construction, preserves
the frozen selected settings, and keeps the existing refit seed convention and
22/13/10 epoch budgets.

Added refit protocol metadata, configuration and source fingerprints, stable
model state hashes, serialized train/validation prediction records, and
in-memory versus safe-reload parity checks. Added
`scripts.run_gat_gru --refit-only`, which loads the completed Checkpoint 2.4
selected settings without repeating CV, plus the read-only
`scripts.audit_refit_parity` comparison between corrected standalone and full
reference ablation refits. New output paths are immutable and previous
experiment directories are preserved.

Added a regression test proving that unrelated Python, NumPy and PyTorch RNG
consumption cannot change a final refit's loss history or state fingerprint.
Documentation now records the corrected protocol, artifact contracts and
PowerShell commands for smoke runs, frozen standalone refits, all seven
ablations and the final parity audit. No packages, live experiments, held-out
test data, existing artifacts, containers, commits or pushes were used in this
checkpoint.

## Phase 3.1 — operational incident-driven RCA

Added the label-free `src/clinweave/rca/` inference package. It accepts an
external incident trigger and causally bounded prepared graph windows, or
normalized `MLGraphSnapshot` windows using the existing training-fitted
statistics. Replay is restricted to train and validation samples and does not
pass supervised labels into inference.

Added verified frozen GATv2-GRU and explicit XGBoost comparator loading,
label-free tensor collation, deterministic seven-service ranking, telemetry
coverage/missing-data reporting, JSON result serialization and the bounded
`scripts/smoke_rca.py` replay command. No held-out samples, model weights,
datasets, registries, containers or live telemetry were modified.

## Checkpoint 2.5B-R — Windows-safe staging promotion

Added `scripts/experiment_promotion.py` to centralize final staging
validation and bounded Windows sharing-lock retries. GATv2-GRU refit and
ablation promotion now verify complete manifests, all horizons, expected
checkpoints, SHA-256 hashes, model fingerprints, train/validation results and
predictions, reload parity, frozen source configuration, provenance and the
absence of held-out test access before promotion.

Added `--finalize-staging` and `--staging-dir` to both experiment runners.
Finalization performs no dataset loading or training, never overwrites an
existing destination, and preserves failed or incomplete staging evidence.
The preserved `incomplete_run.json` from a promotion-only failure remains
allowed only when the complete manifest and every required artifact pass
validation. Added isolated regression coverage for transient locks,
incomplete staging, successful finalization and destination protection.

No model artifacts, raw telemetry, prepared datasets or campaign results were
modified. No packages, experiments, containers, commits or pushes were used.

## Checkpoint 2.5C — frozen model registry and held-out evaluation boundary

Added `src/clinweave/ml/model_registry.py`, `src/clinweave/ml/final_evaluation.py`,
`scripts/freeze_models.py` and `scripts/evaluate_frozen_models.py`. The freeze
path validates the final dataset and incident split provenance, the 2.5B-R
parity evidence, all canonical model artifacts and raw SHA-256 hashes. It
freezes exactly twelve configurations and excludes the duplicate full ablation
reference from the model count.

The final runner has a deliberate authorization boundary. Without
`--authorize-test-evaluation` it cannot load test data. With authorization it
only loads the frozen registry and test partition, evaluates 21 incidents per
horizon at 20/40/60 seconds, and writes immutable staged results with
incident-level rankings, runtimes, shared metrics, Wilson intervals and paired
bootstrap comparisons. It does not train, tune, refit normalization or modify
any prior artifact. The real held-out evaluation was not executed in this
checkpoint.

## Checkpoint 3.2 — explainable incident-driven RCA

Added `src/clinweave/rca/explainability.py` and
`OperationalRCAEngine.explain()`. Explanations preserve the original result
reference and provide normalized baseline/incident telemetry evidence,
availability flags, bounded deterministic occlusion sensitivity, and actual
caller-to-callee dependency evidence. Score and rank changes are explicitly
model sensitivity rather than causal proof or calibrated certainty.

Perturbations use immutable in-memory copies, rebuild node values and masks,
retain causal cutoffs, and remove only observed edges. Missing telemetry and
empty dependency graphs are reported rather than filled. Added focused tests
and `--explain`/`--explanation-output` to `scripts/smoke_rca.py`. No registry,
model, dataset, held-out sample, raw artifact, container or dependency was
modified.

## Checkpoint 3.3 — live incident-driven RCA

Added `src/clinweave/rca/live.py` with bounded Prometheus, Loki and Tempo
collection, independent Tempo discovery, query-padding metadata, modality
quality, observed correlation IDs and separate collection/inference latency.
Live graph construction reuses the existing graph feature schema and causal
window functions, materializes all seven services, applies the frozen
training normalizer and keeps observed trace edges and masks intact.

Added `scripts/live_rca.py` for direct label-free operational inference and
`scripts/smoke_live_rca.py` for a controlled synthetic incident procedure.
The latter delegates fault TTL and cleanup to the existing scenario runner and
is read-only unless `--execute` is supplied. Added synthetic end-to-end live
collector, graph, missing-telemetry and latency tests. No Docker operation,
fault injection, model/dataset/registry change, held-out access, dependency
installation, commit or push was performed.

## Checkpoint 3.4 — workflow-aware impact and blast radius

Added `src/clinweave/rca/impact.py` and
`scripts/assess_workflow_impact.py`. Reports deduplicated correlated workflow
outcomes, baseline-relative error and latency measurements, configurable
synthetic criticality weights, measured service failures, and reverse
reachability paths from the selected RCA candidate over observed trace edges.
Measured failures and inferred dependent-service impact remain separate. Partial
RCA quality produces explicit limitations and `actionable_rca=false`; optional
scenario observations are included only in a validation-only comparison.

## Checkpoint 3.4 validation refinement

Preserved measured gateway request durations and trace IDs in live workflow
evidence so impact reports can calculate latency only from available telemetry.
Missing durations remain null with an explicit limitation. Tightened the
validation-only comparison to match live-observed correlation IDs and require
scenario request completion timestamps within the live analytical window;
out-of-window and unmatched records are reported rather than counted.

## Phase 4.1 — explainable dependency-aware recovery planning

Added `src/clinweave/recovery/` and `scripts/plan_recovery.py`. The advisory
planner creates deterministic investigation, measured-candidate remediation
and recovery-verification steps using RCA quality, measured failures,
workflow-impact priority and observed dependency edges. Caller-to-callee
relationships order callees before callers, while cycles and missing edges are
reported explicitly. No infrastructure commands are emitted or executed;
state-changing recommendations require human approval. Ground-truth fault and
scenario metadata are ignored.

## Checkpoint 5.1 — integrated FastAPI backend

Added `src/clinweave/api/` and integrated `clinweave.app` endpoints for health,
readiness, supported models, incident submission, bounded job status and
complete results. The analysis service reuses the existing live telemetry,
RCA, explanation, workflow-impact and advisory recovery components without
executing remediation. Live and allowlisted replay requests are distinct;
reports are persisted under `artifacts/incident_reports/` and never modify
research artifacts. Input validation rejects arbitrary paths, labels, fault
metadata and unsupported horizons. Added API orchestration tests and replay
boundary coverage. No packages, containers, experiments, held-out samples,
commits or pushes were used.
