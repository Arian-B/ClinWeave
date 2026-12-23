# ClinWeave Architecture

## Status of this document

This is a planned high-level architecture for the research project. At Checkpoint 1.1, only the Python package boundary, FastAPI application, and health endpoint are implemented. The remaining components below are architectural direction, not delivered functionality.

## Planned data flow

1. Synthetic healthcare microservices generate reproducible incident scenarios and workload events.
2. Observability adapters collect synthetic metrics, logs, and distributed traces without connecting to production systems.
3. An incident session normalizes and correlates telemetry over a defined time window.
4. A temporal dependency-graph component represents service relationships and incident-time evidence.
5. Root-cause analysis ranks likely initiating services or components using graph-based analytical methods.
6. Explanation components attach supporting telemetry and dependency evidence to each ranking.
7. Workflow-impact analysis maps affected services to synthetic healthcare workflows.
8. Recovery planning produces prioritized recommendations that respect service dependencies.
9. Experiment pipelines evaluate the analytical components against generated, versioned scenarios.

The project does not include failure prediction, forecasting, or anomaly detection in the core flow.

## System boundaries

- **Backend and analytical engines:** Python package under `src/clinweave`; owns API boundaries, correlation, graph analysis, explanation, impact assessment, and recovery planning as they are implemented in later checkpoints.
- **Simulated healthcare services:** `services/simulated`; synthetic workload and incident producers only. They must not depend on real hospital systems.
- **Observability configuration:** `observability`; local, reproducible configuration and schemas for synthetic telemetry.
- **Data and experiments:** `data_generation` and `experiments`; own scenario generation, evaluation runs, and reproducible experiment metadata.
- **Frontend boundary:** `frontend`; reserved for a future TypeScript/React client communicating through explicit backend APIs.
- **Artifacts and models:** `artifacts` and `models`; generated outputs only, excluded from source control by default.

No database, Kubernetes deployment, cloud infrastructure, or production integration is part of this checkpoint.
