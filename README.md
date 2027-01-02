# ClinWeave

ClinWeave is an incident-driven reliability and root-cause analysis platform
for synthetic hospital microservice environments.

It correlates metrics, logs and distributed traces; builds temporal service
dependency graphs; ranks likely root causes; explains rankings with telemetry
evidence; and evaluates disruption to dependent healthcare workflows.

The project is research-only:

- Healthcare data and workloads are synthetic.
- Production hospital systems and real patient data are out of scope.
- Failure prediction, forecasting and anomaly detection are excluded.
- Ground-truth labels are kept separate from model inputs.

## How it works

```text
Synthetic services
        |
Metrics, logs and traces
        |
OpenTelemetry Collector
        |
Temporal graph snapshots
        |
Statistical / XGBoost / GATv2-GRU RCA
        |
Ranked service explanations and evaluation reports
```

Workflow impact and blast-radius reports can be generated from a saved live
RCA result. They use measured correlated workflow outcomes and observed trace
edges; incomplete telemetry is reported as non-actionable.

The testbed contains seven independently running FastAPI services:

`gateway`, `auth`, `ehr`, `lab`, `pharmacy`, `billing`, and `records-store`.

Observed trace relationships provide graph edges. The expected dependency
manifest is evaluation ground truth only and never fills missing topology.

## Repository layout

```text
src/clinweave/          Analytical backend and ML contracts
services/simulated/     Synthetic healthcare microservices
observability/          Collector and telemetry configuration
scripts/                Campaign, dataset and experiment commands
tests/                  Automated tests
docs/                   Architecture and schema documentation
artifacts/              Local datasets, models and reports
frontend/               Reserved for future UI work
```

Important documentation:

- [Architecture](docs/architecture.md)
- [Dataset schema](docs/dataset-schema.md)
- [ML architecture](docs/ml-architecture.md)
- [Development log](docs/development-log.md)

## Development setup

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest -q
```

The optional ML environment is separate from the healthcare service images.
Use `requirements-ml-cpu.txt` for the pinned CPU stack.

Assess a saved live result:

```powershell
& $Py scripts\assess_workflow_impact.py `
  --live-result artifacts\live_rca_smoke\live-rca-result-r01.json `
  --output artifacts\impact\live-rca-result-r01-impact.json
```

Generate an advisory recovery plan from saved RCA and impact reports:

```powershell
& $Py scripts\plan_recovery.py `
  --live-result artifacts\live_rca_smoke\results\live-rca-87ed5e84.json `
  --impact-report artifacts\impact\live-rca-87ed5e84-impact-refined-r01.json `
  --output artifacts\recovery\live-rca-87ed5e84-plan-r01.json
```

The planner orders observed prerequisites before callers, separates
investigation, remediation and verification, and never executes infrastructure
commands. State-changing recommendations require human approval.

## Integrated API

The Phase 5.1 backend runs the existing live telemetry, RCA, explanation,
workflow-impact and advisory-recovery components as one bounded job. Reports
are written to `artifacts/incident_reports/`; research artifacts are unchanged.

```powershell
$Py = ".\.venv\Scripts\python.exe"
& $Py -m pytest -q tests\test_api.py
& $Py -m uvicorn clinweave.app:app --app-dir src --host 127.0.0.1 --port 8200
```

Use `GET /api/v1/readiness` and `GET /api/v1/models`, submit an analysis with
`POST /api/v1/incidents`, then poll
`GET /api/v1/incidents/{job_id}/status` and read
`GET /api/v1/incidents/{job_id}/result`. Supported horizons are 20, 40 and
60 seconds. Replay requests use the catalog key `live-rca-87ed5e84`; replay
files are allowlisted and cannot be supplied as arbitrary paths. Recovery
output is advisory only and never executes actions.

## Run the synthetic testbed

From the repository root:

```powershell
docker compose up --build -d
docker compose ps
```

The gateway is available only through:

```text
http://127.0.0.1:8100
```

Health check:

```powershell
Invoke-RestMethod http://127.0.0.1:8100/health
```

Stop the stack:

```powershell
docker compose down
```

## Generate and prepare research data

The campaign and graph pipeline are resumable and preserve raw artifacts.
Run the audit before preparation:

```powershell
$Py = ".\.venv\Scripts\python.exe"

& $Py scripts\audit_ml_dataset.py `
  --campaign-dir artifacts\datasets\clinweave-final-001 `
  --graph-dir artifacts\datasets\clinweave-final-001\graph_dataset_1_7_3 `
  --report artifacts\audits\clinweave-final-001-ml-integrity.json
```

Prepare the model-ready dataset into a new output directory:

```powershell
& $Py scripts\prepare_ml_dataset.py `
  --campaign-dir artifacts\datasets\clinweave-final-001 `
  --graph-dir artifacts\datasets\clinweave-final-001\graph_dataset_1_7_3 `
  --output artifacts\ml_datasets\clinweave-final-001-2-1E
```

Prepared samples contain seven-service node features, masks, observed dynamic
edges and causal timestamps. Labels and incident metadata are stored
separately. The prepared dataset has 189 training, 63 validation and 63 test
samples across 20-, 40- and 60-second incident horizons.

## ML experiments

Run train/validation baselines:

```powershell
& $Py scripts\run_baselines.py `
  --dataset artifacts\ml_datasets\clinweave-final-001-2-1E `
  --output artifacts\baseline_results\local-run `
  --include-dependency-aware
```

Run the XGBoost comparator with the separate ML environment:

```powershell
$MLPy = ".\.venv-ml\Scripts\python.exe"
& $MLPy scripts\run_xgb_baseline.py `
  --dataset artifacts\ml_datasets\clinweave-final-001-2-1E `
  --output artifacts\xgb_results\local-run `
  --smoke
```

Run the GATv2-GRU smoke check:

```powershell
& $MLPy scripts\smoke_gat_gru.py
```

All experiment outputs are immutable: use a new output directory for each
run. Detailed model and leakage contracts are documented in
`docs/ml-architecture.md`.

## Frozen registry and final evaluation

The registry freezes twelve canonical model configurations and records hashes
for their source artifacts. Freezing does not access test samples:

```powershell
& $Py scripts\freeze_models.py `
  --output artifacts\model_registry\checkpoint-2-5C-frozen

& $Py -c "from clinweave.ml.model_registry import load_and_verify_registry; load_and_verify_registry('artifacts/model_registry/checkpoint-2-5C-frozen'); print('freeze verified')"
```

Held-out evaluation is a separate, explicit operation. It performs inference
only and reports metrics independently for all three horizons:

```powershell
& $Py scripts\evaluate_frozen_models.py `
  --registry artifacts\model_registry\checkpoint-2-5C-frozen `
  --output artifacts\final_evaluation\checkpoint-2-5C `
  --authorize-test-evaluation
```

The 60-second horizon is the primary comparison. Results include incident-
level rankings, shared RCA metrics, Wilson intervals and paired bootstrap
comparisons.

## Current status

The repository contains the synthetic testbed, observability pipeline, causal
graph dataset tooling, frozen-model evaluation and operational replay RCA
engine. Operational RCA accepts an external incident trigger and causal graph
windows, then returns ranked services with explicit telemetry coverage. It does
not predict failures, require fault labels, or execute recovery actions.

Run a bounded validation replay with a verified frozen model:

```powershell
$Py = ".\.venv\Scripts\python.exe"
& $Py scripts\smoke_rca.py `
  --registry artifacts\model_registry\checkpoint-2-5C-successor `
  --dataset artifacts\ml_datasets\clinweave-final-001-2-1E `
  --split validation `
  --horizon 20 `
  --model gatv2-gru
```

Use `--model xgboost-ranker` for the frozen comparator. Replay is restricted to
training and validation data; live telemetry adapters are label-free and do
not require the held-out partition.

Add a bounded explanation to a replay:

```powershell
& $Py scripts\smoke_rca.py `
  --registry artifacts\model_registry\checkpoint-2-5C-successor `
  --dataset artifacts\ml_datasets\clinweave-final-001-2-1E `
  --split validation --horizon 20 --model gatv2-gru `
  --explain `
  --explanation-output artifacts\rca_explanations\validation-20s.json
```

Explanations contain normalized telemetry evidence, bounded model-sensitivity
results and actual observed dependencies. They do not claim causality or
calibrated certainty and remain restricted to train/validation replay.

Run live RCA against the local observability APIs with a verified frozen model:

```powershell
& $Py scripts\live_rca.py `
  --registry artifacts\model_registry\checkpoint-2-5C-successor `
  --normalization artifacts\ml_datasets\clinweave-final-001-2-1E\normalization\training_baseline_stats.json `
  --model gatv2-gru --incident-id live-incident-001 `
  --trigger-utc "2027-01-01T12:00:00+00:00" --horizon 20 `
  --output artifacts\live_rca\live-incident-001.json
```

The live collector uses bounded Prometheus, Loki and Tempo polling with up to
three historical 20-second baseline windows. Collection padding is excluded
from graph features. For a controlled synthetic incident, use the dry-run
first and let the existing scenario runner own fault TTL and cleanup:

```powershell
& $Py scripts\smoke_live_rca.py `
  --target-service lab --fault-type http_503 --severity 1.0 `
  --execute
```
