# ClinWeave

ClinWeave is a research platform for incident-driven reliability and incident management in synthetic hospital microservice environments. It will correlate telemetry, build temporal dependency graphs, localize and explain likely root causes, assess workflow disruption, and recommend dependency-aware recovery actions.

Failure prediction, forecasting, and anomaly detection are outside the core research scope. No real patient data or production hospital infrastructure is required or permitted.

## Current status

Checkpoint 1.1 establishes the project foundation: repository guidance, an extensible directory layout, minimal Python configuration, and a FastAPI health-check smoke test. Analytical engines, simulated services, observability integrations, datasets, experiments, and the frontend are planned but not implemented.

## Local development

The project targets Python 3.11 or 3.12. Dependencies are declared in `pyproject.toml` but are intentionally not installed by this checkpoint.

```powershell
py -3.12 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest
python -m uvicorn clinweave.app:app --reload
```

The health endpoint is available at `http://127.0.0.1:8000/health` when the backend is running.
