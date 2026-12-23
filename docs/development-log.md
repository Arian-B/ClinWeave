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

## Compose networking correction

- Preserved `clinweave-net` as the isolated internal backend network.
- Added the standard bridge network `clinweave-ingress`.
- Attached only `gateway` to both networks while retaining `127.0.0.1:8100:8000`.
- Kept `auth`, `ehr`, `lab`, `pharmacy`, `billing`, and `records-store` exclusively on `clinweave-net`.
- No Python code, service dependency, container, commit, or push was changed or started for this correction.
