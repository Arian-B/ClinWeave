# ClinWeave

ClinWeave is a research platform for incident-driven reliability and incident management in synthetic hospital microservice environments. It will correlate telemetry, build temporal dependency graphs, localize and explain likely root causes, assess workflow disruption, and recommend dependency-aware recovery actions.

Failure prediction, forecasting, and anomaly detection are outside the core research scope. No real patient data or production hospital infrastructure is required or permitted.

## Current status

Checkpoint 2.5A adds a read-only development evaluation audit and a separate
dependency-aware statistical RCA comparator. Existing baseline and GATv2-GRU
results remain unchanged, and no held-out test data is accessed.

## Checkpoint 2.2A — Unified ML evaluation framework

`src/clinweave/ml/evaluation.py` provides a dependency-free prepared-dataset
reader, canonical seven-service RCA score/ranking contract and shared metrics.
The reader validates the frozen `2.1E-1` manifest, dimensions, masks, dynamic
edges, chronology, labels and incident-level partition membership. Test data is
not readable unless the caller explicitly passes `authorize_test=True`.

Evaluation is performed separately for each of the 20, 40 and 60 second
horizons. A call evaluates at most one derived sample per incident, so the 315
derived samples cannot be mistaken for 315 independent incidents. Results
include top-1/top-3, MRR, macro precision/recall/F1, a seven-by-seven confusion
matrix and per-service metrics, with model identity, split, seed, configuration
and dataset provenance serialized in a versioned JSON contract.

The optional CPU ML environment is intentionally separate from healthcare
service dependencies. The locally verified compatibility record is Torch
2.15.0+cpu with PyTorch Geometric 2.8.1, NumPy 2.5.5, SciPy 1.18.1,
scikit-learn 1.10.0 and XGBoost 3.5.0. The exact requirements are in
`requirements-ml-cpu.txt`; its explicit PyTorch index is
`https://download.pytorch.org/whl/cpu`. No ML packages are required to run the
current dependency-free contract tests.

## Local development

The project targets Python 3.11 or 3.12. The testbed image uses Python 3.12. Dependencies are declared in `pyproject.toml`; host dependencies are intentionally not installed by this checkpoint.

```powershell
py -3.12 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest
python -m uvicorn clinweave.app:app --reload
```

## ML dataset integrity and preparation

The final-campaign audit is read-only and reports aggregate integrity results;
it does not expose feature or label values for exploratory development:

```powershell
$Py = ".\.venv\Scripts\python.exe"
& $Py scripts\audit_ml_dataset.py `
  --campaign-dir artifacts\datasets\clinweave-final-001 `
  --graph-dir artifacts\datasets\clinweave-final-001\graph_dataset_1_7_3 `
  --report artifacts\audits\clinweave-final-001-ml-integrity.json
if ($LASTEXITCODE -ne 0) { throw "Final campaign integrity audit failed" }
```

After reviewing a successful audit, prepare into a new, unused output path:

```powershell
& $Py scripts\prepare_ml_dataset.py `
  --campaign-dir artifacts\datasets\clinweave-final-001 `
  --graph-dir artifacts\datasets\clinweave-final-001\graph_dataset_1_7_3 `
  --output artifacts\ml_datasets\clinweave-final-001-2-1E
```

Preparation refuses incomplete or ineligible campaigns, hash mismatches,
qualification/attempt artifacts, invalid temporal sequences and existing
output directories. It produces 189 train, 63 validation and 63 test samples
(three horizons per incident), with node arrays `[7,60]` (30 normalized values
plus 30 mask channels), explicit node masks, observed-node masks, dynamic edge
arrays `[2,E_t]` and `[E_t,6]`, timestamps in metadata, and labels in a
separate directory. Raw telemetry and graph inputs
are never rewritten. See `docs/ml-architecture.md` for the contract and
`docs/dataset-schema.md` for the source graph schema.

If preparation completed serialization but Windows blocked the final rename,
do not rerun preparation. Verify that the destination is absent and finalize
the preserved staging tree with:

```powershell
$Output = "artifacts\ml_datasets\clinweave-final-001-2-1E"
$Staging = "$Output.tmp"
if (Test-Path $Output) { throw "Refusing to overwrite an existing output" }
if (-not (Test-Path $Staging)) { throw "Completed staging directory not found" }

& $Py scripts\prepare_ml_dataset.py `
  --campaign-dir artifacts\datasets\clinweave-final-001 `
  --output $Output `
  --staging-dir $Staging `
  --finalize-staging
```

Finalization validates the completed manifest, quality report, sample counts,
normalization file and source-manifest hashes, then retries transient Windows
sharing locks a bounded number of times. It never overwrites an existing
destination and leaves staging intact if promotion remains blocked.

The analytical foundation health endpoint is available at `http://127.0.0.1:8000/health`.

## Checkpoint 2.2B — RCA baselines

`src/clinweave/ml/baselines.py` implements three dependency-free comparative
baselines. The seeded uniform-random baseline is a chance reference; its
theoretical top-1, top-3 and expected MRR values are recorded separately from
empirical results. The statistical baseline uses masked absolute
baseline-delta channels for request rate, error rate, p95 latency and log-error
frequency, with server-span error as a fallback only when aggregate error rate
is unavailable. Missing values contribute no evidence and are not healthy
zeros. The graph baseline adds bounded upstream propagation over actual
trace-derived directed edges in the current snapshot; it never uses the static
expected topology manifest.

Run a bounded experiment on training and validation only. The output directory
must be new:

```powershell
$Py = ".\.venv\Scripts\python.exe"
& $Py -m scripts.run_baselines `
  --dataset artifacts\ml_datasets\clinweave-final-001-2-1E `
  --output artifacts\baseline_results\checkpoint-2-2B `
  --seed 20270107 `
  --max-incidents 5
```

Omit `--max-incidents` for the complete train/validation baseline run. The
runner evaluates each of the 20, 40 and 60 second horizons independently,
never opens the test split, refuses to overwrite output, and writes a
machine-readable manifest plus one result per baseline/split/horizon.

## Checkpoint 2.2C — XGBoost ranking baseline

The optional `src/clinweave/ml/xgb_baseline.py` implementation trains one
`XGBRanker` with a pairwise ranking objective per horizon. Each incident and
horizon becomes a group of seven candidate-service rows with exactly one
relevant label. Candidate features contain only causal node telemetry,
explicit masks, observed-node indicators, temporal summaries, historical
baseline summaries and measured incoming/outgoing edge summaries.

Bounded smoke experiment:

```powershell
$MLPy = ".\.venv-ml\Scripts\python.exe"
& $MLPy -m scripts.run_xgb_baseline `
  --dataset artifacts\ml_datasets\clinweave-final-001-2-1E `
  --output artifacts\xgb_results\checkpoint-2-2C-smoke `
  --seed 20270107 `
  --smoke
```

Full train/validation experiment:

```powershell
& $MLPy -m scripts.run_xgb_baseline `
  --dataset artifacts\ml_datasets\clinweave-final-001-2-1E `
  --output artifacts\xgb_results\checkpoint-2-2C-full `
  --seed 20270107
```

The runner never loads the held-out test split, refuses output overwrites and
saves models, selected configurations, feature schema, provenance, runtime
measurements and horizon-specific results. Ranking scores are raw model scores,
not calibrated probabilities.

## Checkpoint 2.3A — Temporal graph tensor preparation

The optional tensor adapter is isolated under `src/clinweave/ml/tensor_adapter.py`.
It converts the validated causal sequences into typed PyTorch tensors while
preserving seven-service node identity, masks, observed edges, timestamps and
variable sequence lengths. Batch collation uses PyG `Data`/`Batch` objects per
time step and a separate temporal padding mask; padding is never represented as
missing service telemetry.

Bounded shape-only smoke check:

```powershell
$MLPy = ".\.venv-ml\Scripts\python.exe"
& $MLPy scripts\smoke_tensor_adapter.py `
  --dataset artifacts\ml_datasets\clinweave-final-001-2-1E `
  --split validation `
  --max-incidents 2
```

The smoke script does not train a model and does not open the test partition.

## Checkpoint 2.3B — Edge-aware GATv2-GRU model

`src/clinweave/ml/gat_gru.py` consumes the `TensorTemporalBatch` contract from
Checkpoint 2.3A. For every valid time step it applies an edge-aware
`GATv2Conv` with six-dimensional edge attributes and `add_self_loops=False`.
The only message-passing edges are the observed caller-to-callee edges in the
prepared graph. A residual projection supplies representations for isolated
services and empty edge sets. Node values, explicit feature masks and the
observed-node flag are encoded separately from temporal padding.

The spatial embeddings are passed through one shared GRU independently for
each of the seven services. Packed sequences use the adapter's sequence
lengths, so padded time steps cannot alter the final hidden states. A shared
linear head returns seven finite logits in canonical inventory order; logits
are ranking scores, not calibrated probabilities. Labels and all metadata stay
outside the graph tensors.

The model has optional configuration switches for spatial-only, temporal-only,
edge-attribute, feature-mask and observed-node ablations. The
`reverse_message_direction` option reverses edges only for a clearly marked
computational ablation; the underlying observed edge direction is unchanged.
No self-loop telemetry or expected-topology edges are introduced.

Run the bounded synthetic forward/backward smoke test in the optional ML
environment:

```powershell
$MLPy = ".\\.venv-ml\\Scripts\\python.exe"
& $MLPy scripts\\smoke_gat_gru.py
```

Run the dependency-gated model tests:

```powershell
& $MLPy -m pytest -q tests\\test_ml_tensor_adapter.py tests\\test_ml_gat_gru.py
```

The model imports PyTorch and PyTorch Geometric lazily and does not add either
dependency to healthcare service images.

## Checkpoint 2.4 — Reproducible GATv2-GRU training

`src/clinweave/ml/training.py` trains independent models for 20, 40 and 60
seconds. It uses cross-entropy over seven service logits, AdamW, gradient
clipping at 1.0, deterministic CPU settings, bounded threads and fixed batch
ordering. Three incident-grouped folds are used only within the training
partition. The initial non-Cartesian search contains three configurations:

```text
hidden=16, learning_rate=0.001, dropout=0.1
hidden=32, learning_rate=0.001, dropout=0.2
hidden=32, learning_rate=0.003, dropout=0.1
```

Selection uses mean fold MRR with deterministic configuration-order tie
breaking. The selected model is refit on all training incidents using the
median fold early-stopping epoch as its bounded epoch budget. The prepared
normalizer was fitted once using all training baselines, so internal CV scores
are comparative model-selection measurements rather than unbiased
fold-preprocessed estimates.

Run the focused regression tests with the existing virtual environment:

```powershell
$Py = ".\.venv\Scripts\python.exe"
& $Py -m pytest -q tests\test_ml_tensor_adapter.py tests\test_ml_gat_gru.py tests\test_ml_training.py
```

Bounded smoke training uses six incidents per split and a maximum of 20 epochs:

```powershell
$Py = ".\.venv\Scripts\python.exe"
& $Py scripts\run_gat_gru.py `
  --dataset artifacts\ml_datasets\clinweave-final-001-2-1E `
  --output artifacts\gat_gru_results\checkpoint-2-4-smoke `
  --seed 20270107 `
  --smoke
```

Full train/validation training uses the documented 100-epoch maximum and
15-epoch patience:

```powershell
& $Py scripts\run_gat_gru.py `
  --dataset artifacts\ml_datasets\clinweave-final-001-2-1E `
  --output artifacts\gat_gru_results\checkpoint-2-4-full `
  --seed 20270107 `
  --batch-size 8 `
  --threads 1 `
  --max-epochs 100 `
  --patience 15
```

Outputs contain per-horizon state dictionaries, architecture and training
configuration metadata, fold assignments, histories, parameter counts,
runtime measurements, provenance and shared train/validation evaluation
results. Existing output directories and incomplete `.tmp` runs are refused;
failed runs leave their staging tree and `incomplete_run.json` as evidence.
The runner never calls `PreparedDatasetReader.load("test")`.

Cross-validation folds stratify by target service and fault type where
available and carry one deterministic fold cursor across strata. The planned
63 training incidents therefore produce three 21-incident validation folds
and three 42-incident training folds without crossing incident boundaries.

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

The scenario runner writes `artifacts/scenarios/<timestamp-id>/ground_truth/incident_manifest.json` and `observations/workflow_results.json`. Ground-truth fault labels remain separate from telemetry and observed workflow results. Each phase uses a monotonic deadline: early workload completion waits until the configured duration, while slow requests are allowed to finish and are marked invalid when the bounded overrun limit is exceeded. Phase observations record configured versus actual elapsed duration, workload activity bounds, deadline waiting and scheduling deviation. The runner clears the container-local fault configuration in a `finally` block and the service automatically expires stale configurations.

The default fault-control TTL is the intended fault-active duration plus a bounded
2-second expiration safety margin. Override the safety margin or invalid-phase
overrun threshold explicitly when needed:

```powershell
python scripts/run_scenario.py `
  --target-service lab `
  --fault-type http_503 `
  --severity 1.0 `
  --baseline-seconds 60 `
  --fault-seconds 60 `
  --recovery-seconds 60 `
  --request-rate 1 `
  --seed 42 `
  --max-phase-overrun-seconds 5 `
  --fault-expiration-safety-margin-seconds 2
```

Existing artifacts and campaign manifests are never rewritten by this timing
correction; it applies only to newly executed scenarios.

Trace verification in `scripts/smoke_observability.py` loads `expected_dependency_manifest.json` only as evaluation ground truth, fetches actual Tempo traces, and verifies parent-child CLIENT→SERVER span relationships for every expected dependency edge.

## Dataset collection

`scripts/collect_dataset.py` runs incidents sequentially, records actual UTC phase boundaries and fault-control timestamps from each scenario, and collects telemetry over those recorded windows. Workflow correlation IDs are deterministic within a run scope and unique across runs. Collection waits only for the configured bounded ingestion period; missing metrics, logs, traces, query failures, and incomplete traces are recorded as data-quality issues rather than fabricated.

Telemetry collection adds a bounded telemetry-only padding interval with
`--query-padding-seconds` (15 seconds by default). It preserves the original
phase boundaries for analytical use, filters Loki and Tempo results to the
phase's assigned correlation IDs, and records the padded query range in phase
metadata. Tempo discovery is independent of Loki: the collector searches the
pinned Tempo 2.6 API using the `clinweave.correlation_id` span attribute and
uses Loki-derived trace IDs only as a compatibility supplement. Complete
request-level log and trace coverage remains mandatory for dataset eligibility.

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

## Balanced research campaign

Checkpoint 1.7 defines seven target services × three controlled fault types ×
five independent repetitions (105 incidents). Repetitions 1–3 are training,
repetition 4 is validation, and repetition 5 is testing for every
service/fault stratum. The execution order, workload rate, fault severity,
scenario seed, run-scoped correlation ID, and split assignment are deterministic
from `--campaign-id` and `--seed`. Pilot artifacts are explicitly excluded from
the campaign split manifest.

Plan the first bounded batch without starting Docker:

```powershell
.\.venv\Scripts\python.exe scripts\collect_dataset.py `
  --full-campaign `
  --campaign-purpose qualification `
  --campaign-id checkpoint-1-7-2-qualification `
  --seed 20270107 `
  --batch-size 5 `
  --baseline-seconds 60 `
  --fault-seconds 60 `
  --recovery-seconds 60 `
  --dry-run
```

After the testbed is already running, execute a bounded batch:

```powershell
.\.venv\Scripts\python.exe scripts\collect_dataset.py `
  --full-campaign `
  --campaign-purpose qualification `
  --campaign-id checkpoint-1-7-2-qualification `
  --seed 20270107 `
  --batch-size 5 `
  --baseline-seconds 60 `
  --fault-seconds 60 `
  --recovery-seconds 60
```

Resume the next bounded batch:

```powershell
.\.venv\Scripts\python.exe scripts\collect_dataset.py `
  --full-campaign `
  --campaign-purpose qualification `
  --campaign-id checkpoint-1-7-2-qualification `
  --seed 20270107 `
  --batch-size 5 `
  --resume
```

The full resumable campaign uses the same command without `--batch-size` (105
is the default). It writes `campaign_manifest.json`,
`experiment_split_manifest.json`, and `campaign_summary.json` alongside the
existing per-incident raw/observation/ground-truth/metadata directories.
Interrupted runs preserve completed artifacts and can be resumed. Scenario
execution failures, verified fault timestamps, workload counts, and per-phase
telemetry coverage remain campaign audit metadata, not model features.

Checkpoint 1.7.4R stages every retry in an immutable
`attempts/<scenario-id>/<attempt-id>/` directory with a fresh run and
correlation namespace. Failed or interrupted attempts are retained; only
hash-verified execution- and telemetry-complete attempts are promoted to the
canonical `scenarios/<scenario-id>/` layout. Existing eligible scenarios are
never replaced. Use `--dry-run` before recovery to review pending retries and
unexecuted incidents. Resume stops after a bounded consecutive-failure
threshold.

For a bounded recovery, preview one logical incident first, then execute one
attempt and continue in small batches:

```powershell
$Py = ".\.venv\Scripts\python.exe"
& $Py scripts\collect_dataset.py --full-campaign --campaign-id clinweave-final-001 --campaign-purpose final --resume --batch-size 1 --seed 20270107 --artifacts-dir artifacts\datasets --dry-run
& $Py scripts\collect_dataset.py --full-campaign --campaign-id clinweave-final-001 --campaign-purpose final --resume --batch-size 1 --seed 20270107 --artifacts-dir artifacts\datasets --max-consecutive-failures 3
& $Py scripts\collect_dataset.py --full-campaign --campaign-id clinweave-final-001 --campaign-purpose final --resume --batch-size 5 --seed 20270107 --artifacts-dir artifacts\datasets --max-consecutive-failures 3
```

The first command is read-only. The recovery runner preserves the existing
temporary manifest as evidence, assigns fresh attempt IDs and correlation
scopes, and stops with a nonzero status after the configured consecutive
failure limit.

Use `--ingestion-wait-seconds` and `--poll-interval-seconds` to control bounded
collection polling. The output schema is documented in `docs/dataset-schema.md`.
The campaign runner does not train models or extract analytical features.

## Telemetry reliability and qualification policy

Checkpoint 1.7.2 separates scenario execution completion from telemetry quality
and final dataset eligibility. The default policy requires complete per-phase
Loki/Tempo correlation coverage, rejects explicit query truncation, and stops
after a bounded number of collection attempts. Partial telemetry remains raw
and is reported. `--recollect-partial` performs a new telemetry collection for
an already completed execution under `recollections/`; it does not rerun the
incident or overwrite canonical raw files. Checkpoint 1.7 is qualification-only.

Run a fresh five-incident qualification batch (with the testbed already
running) using a distinct campaign ID:

```powershell
.\.venv\Scripts\python.exe scripts/collect_dataset.py `
  --full-campaign `
  --campaign-purpose qualification `
  --campaign-id checkpoint-1-7-2-qualification `
  --seed 20270107 `
  --batch-size 5 `
  --baseline-seconds 60 `
  --fault-seconds 60 `
  --recovery-seconds 60
```

Resume that batch without rerunning completed executions:

```powershell
.\.venv\Scripts\python.exe scripts/collect_dataset.py `
  --full-campaign `
  --campaign-purpose qualification `
  --campaign-id checkpoint-1-7-2-qualification `
  --seed 20270107 `
  --batch-size 5 `
  --resume
```

Use a new ID for the final campaign; never reuse `checkpoint-1-7`:

```powershell
.\.venv\Scripts\python.exe scripts/collect_dataset.py `
  --full-campaign `
  --campaign-purpose final `
  --campaign-id final-20270107 `
  --seed 20270107 `
  --batch-size 5
```

## Offline graph dataset construction

The graph builder reads existing artifacts only; it does not contact telemetry
services or start incidents. It constructs dependency edges exclusively from
actual CLIENT-to-SERVER parent-child relationships in retrieved Tempo traces.
The static expected dependency manifest is not used to fill missing edges.

```powershell
.\.venv\Scripts\python.exe scripts\build_graph_dataset.py `
  --input artifacts\datasets\pilot-001 `
  --output artifacts\datasets\pilot-001\graph_dataset_1_7_3 `
  --window-seconds 20
```

Audit only the generated quality reports by inspecting:

```powershell
Get-Content artifacts\datasets\pilot-001\graph_dataset_1_7_3\quality_summary.json
Get-ChildItem artifacts\datasets\pilot-001\graph_dataset_1_7_3\scenarios\*\quality\data_quality.json
```

Features use only observations available in each timestamp window and prior
baseline observations. Fault labels, target services, phase names, scenario
configuration, and run IDs are stored separately or used only for audit and
supervision. See `docs/dataset-schema.md` for the output contract and feature
definitions.

The collector and graph loader canonicalize Tempo hexadecimal trace IDs before
deduplication. Equivalent IDs differing only by leading zeroes are counted as
one trace; raw telemetry is preserved and duplicate counts remain available in
collection quality metadata.

Scenario phases require both monotonic and recorded UTC elapsed durations to
meet their configured length. A bounded real-time UTC guard handles small clock
discrepancies; phases that remain short after the permitted overrun are marked
invalid rather than receiving artificial timestamps.

## Checkpoint 2.5A — Development evaluation audit and dependency-aware comparator

`scripts/audit_ml_experiments.py` performs a read-only audit of the existing
train/validation artifacts from Checkpoints 2.2B–2.4. It verifies shared
dataset provenance, expected 63/21 incident counts, horizon coverage, GATv2-GRU
fold isolation, completion metadata, and the absence of held-out test access.
The report includes per-service metrics, train/validation gaps, convergence
summaries, observed gateway bias, and feature-policy checks. Existing result
files are never rewritten. Per-incident paired results remain unavailable
because the historical artifacts contain aggregate metrics rather than
serialized predictions.

Run the audit without opening prepared sample files:

```powershell
$Py = ".\.venv\Scripts\python.exe"
& $Py -m scripts.audit_ml_experiments `
  --baseline-directory artifacts\baseline_results\checkpoint-2-2B-full `
  --xgb-directory artifacts\xgb_results\checkpoint-2-2C-full `
  --gat-directory artifacts\gat_gru_results\checkpoint-2-4-full `
  --output artifacts\audits\checkpoint-2-5A-development.json
```

If the optional ML environment is available, `--recompute` performs bounded,
read-only inference using only existing train and validation checkpoints; it
still never loads the test partition:

```powershell
& $MLPy -m scripts.audit_ml_experiments `
  --dataset artifacts\ml_datasets\clinweave-final-001-2-1E `
  --baseline-directory artifacts\baseline_results\checkpoint-2-2B-full `
  --xgb-directory artifacts\xgb_results\checkpoint-2-2C-full `
  --gat-directory artifacts\gat_gru_results\checkpoint-2-4-full `
  --recompute `
  --output artifacts\audits\checkpoint-2-5A-development-recomputed.json
```

The original `graph-statistical` baseline is unchanged. The separately named
`dependency-aware-statistical` comparator uses local masked deviations plus
degree-normalized, capped corroboration from anomalous callers into a callee.
It does not sum downstream callee evidence into callers, which avoids an
uncontrolled gateway bonus. It uses only current observed trace edges and can
be included in a new baseline run:

```powershell
& $Py -m scripts.run_baselines `
  --dataset artifacts\ml_datasets\clinweave-final-001-2-1E `
  --output artifacts\baseline_results\checkpoint-2-5A-smoke `
  --seed 20270107 `
  --max-incidents 5 `
  --include-dependency-aware
```

No held-out metrics, retraining, dependency installation, container operation,
or historical artifact modification is performed by these commands.

## Checkpoint 2.5B — controlled architecture and telemetry ablations

`src/clinweave/ml/ablations.py` defines seven named controls over the actual
declared graph feature schema: `full-gatv2-gru`, `gru-only`, `gatv2-only`,
`without-edge-attributes`, `without-application-logs`, `without-traces`, and
`metrics-only`. Modality membership is derived from the base feature names in
`contracts.py`; baseline-delta and baseline-ratio channels inherit the same
modality. Excluded channels have both values and masks cleared, and trace-free
variants remove observed topology rather than rebuilding it from the expected
dependency manifest. The observed-node mask is recomputed from retained
availability when a modality is removed.

`scripts/run_ablations.py` retrains every variant from scratch, but reuses the
selected Checkpoint 2.4 configuration and per-horizon refit epoch budget. This
is a matched component-contribution comparison, not independently optimized
performance. `gru-only` disables graph message passing; `gatv2-only` uses the
final causal snapshot representation without learned recurrence. Historical
baseline context is still present in the input sequence in that variant, so
removing recurrence does not remove all historical information.

Only train and validation partitions are loaded. Each output contains a
manifest, frozen-source hashes, variant/horizon metadata, state-dictionary
checkpoints, aggregate evaluation JSON, paired incident prediction records,
loss histories, parameter counts and runtime measurements. Scores remain raw
ranking scores rather than probabilities. Outputs are immutable: an existing
destination or staging directory causes a failure and incomplete staging is
preserved.

Bounded smoke run:

```powershell
$MLPy = ".\.venv-ml\Scripts\python.exe"
& $MLPy -m scripts.run_ablations `
  --dataset artifacts\ml_datasets\clinweave-final-001-2-1E `
  --source-training artifacts\gat_gru_results\checkpoint-2-4-full `
  --output artifacts\ablation_results\checkpoint-2-5B-smoke `
  --seed 20270107 `
  --smoke
```

Full train/validation run (do not use a held-out test reader):

```powershell
& $MLPy -m scripts.run_ablations `
  --dataset artifacts\ml_datasets\clinweave-final-001-2-1E `
  --source-training artifacts\gat_gru_results\checkpoint-2-4-full `
  --output artifacts\ablation_results\checkpoint-2-5B-full `
  --seed 20270107 `
  --threads 1
```

Compact result extraction after a completed run:

```powershell
$Report = Get-Content artifacts\ablation_results\checkpoint-2-5B-full\comparative_report.json | ConvertFrom-Json
$Report.metrics | Select-Object variant, split, horizon_seconds, @{Name="MRR";Expression={$_.metrics.mean_reciprocal_rank}}, @{Name="Top1";Expression={$_.metrics.top1_accuracy}} | Format-Table
```

Tests and the smoke command require the separately maintained ML environment;
no healthcare service image imports PyTorch or PyTorch Geometric.

## Checkpoint 2.5B-R — deterministic final refits

The corrected refit protocol is `2.5B-R-1`. It resets Python, NumPy and
PyTorch RNG state immediately before every final model is constructed, then
uses the frozen Checkpoint 2.4 selected configuration and epoch budget (22, 13
and 10 epochs for 20, 40 and 60 seconds). The normal runner still performs its
original cross-validation selection; `--refit-only` skips selection and reads
the frozen settings from `checkpoint-2-4-full`. Existing experiment directories
are never modified.

Run regression tests and a bounded synthetic refit smoke check:

```powershell
$MLPy = ".\.venv-ml\Scripts\python.exe"
& $MLPy -m pytest -q tests\test_ml_training.py tests\test_ml_ablations.py
& $MLPy -m scripts.run_gat_gru `
  --dataset artifacts\ml_datasets\clinweave-final-001-2-1E `
  --source-training artifacts\gat_gru_results\checkpoint-2-4-full `
  --output artifacts\gat_gru_results\checkpoint-2-5B-R-smoke `
  --seed 20270107 --refit-only --smoke --threads 1
```

Run the corrected standalone frozen refits:

```powershell
& $MLPy -m scripts.run_gat_gru `
  --dataset artifacts\ml_datasets\clinweave-final-001-2-1E `
  --source-training artifacts\gat_gru_results\checkpoint-2-4-full `
  --output artifacts\gat_gru_results\checkpoint-2-5B-R-standalone `
  --seed 20270107 --refit-only --threads 1
```

Run all seven corrected matched ablations in a fresh directory:

```powershell
& $MLPy -m scripts.run_ablations `
  --dataset artifacts\ml_datasets\clinweave-final-001-2-1E `
  --source-training artifacts\gat_gru_results\checkpoint-2-4-full `
  --output artifacts\ablation_results\checkpoint-2-5B-R-full `
  --seed 20270107 --threads 1
```

The ablation runner always executes the seven declared variants, including
`full-gatv2-gru`; there is no variant-specific tuning or validation-based
checkpoint selection. After both fresh runs complete, perform the independent
full-reference parity audit:

```powershell
& $MLPy -m scripts.audit_refit_parity `
  --standalone artifacts\gat_gru_results\checkpoint-2-5B-R-standalone `
  --ablation artifacts\ablation_results\checkpoint-2-5B-R-full `
  --output artifacts\audits\checkpoint-2-5B-R-parity.json
```

The audit compares state fingerprints, exact train/validation scores and
rankings for all three horizons. It refuses held-out-test claims and does not
select a protocol based on validation accuracy.

### Windows staging recovery

Both experiment runners validate completed staging trees before promotion and
retry transient Windows sharing locks with a bounded backoff. They never
overwrite an existing destination. Finalization does not load the dataset or
retrain; it verifies the complete manifest, all three horizons, checkpoint
hashes and model fingerprints, train/validation results and predictions,
reload-parity records, frozen source configuration, provenance and the
train/validation-only access flag.

Finalize the preserved standalone staging from Checkpoint 2.5B-R with the
Windows ML interpreter:

```powershell
$MLPy = ".\.venv-ml\Scripts\python.exe"
$Output = "artifacts\gat_gru_results\checkpoint-2-5B-R-standalone"
$Staging = "artifacts\gat_gru_results\checkpoint-2-5B-R-standalone.tmp"
if (Test-Path $Output) { throw "Refusing to overwrite an existing destination" }
if (-not (Test-Path $Staging)) { throw "Preserved staging directory not found" }

& $MLPy -m scripts.run_gat_gru `
  --output $Output `
  --finalize-staging `
  --staging-dir $Staging
```

The same recovery mode is available for a completed ablation staging tree:

```powershell
& $MLPy -m scripts.run_ablations `
  --output artifacts\ablation_results\checkpoint-2-5B-R-full `
  --finalize-staging `
  --staging-dir artifacts\ablation_results\checkpoint-2-5B-R-full.tmp
```

If validation or promotion remains blocked, staging is left intact for
inspection and no training is repeated.
