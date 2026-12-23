# ClinWeave Architecture

## Status of this document

This document separates the planned research architecture from delivered components. Checkpoint 1.2 implements the synthetic service testbed and its gateway workflows; analytical correlation, graph analysis, telemetry collection, and recovery logic remain planned.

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

## System boundaries

- **Backend and analytical engines:** Python package under `src/clinweave`; owns API boundaries, correlation, graph analysis, explanation, impact assessment, and recovery planning as they are implemented in later checkpoints.
- **Simulated healthcare services:** `services/simulated`; synthetic workflow handlers only. They must not depend on real hospital systems.
- **Observability configuration:** `observability`; local, reproducible configuration and schemas for synthetic telemetry.
- **Data and experiments:** `data_generation` and `experiments`; own scenario generation, evaluation runs, and reproducible experiment metadata.
- **Frontend boundary:** `frontend`; reserved for a future TypeScript/React client communicating through explicit backend APIs.
- **Artifacts and models:** `artifacts` and `models`; generated outputs only, excluded from source control by default.

No database, Kubernetes deployment, cloud infrastructure, production integration, ML, fault injection, fabricated telemetry, or clinical decision support is part of this checkpoint.
