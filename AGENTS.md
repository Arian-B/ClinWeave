# ClinWeave Engineering Instructions

## Purpose and scope

ClinWeave is a research platform for healthcare IT reliability and incident management in hospital microservice environments. It is intended to correlate synthetic metrics, logs, and distributed traces; construct temporal service-dependency graphs; localize likely incident root causes; explain rankings with telemetry and dependency evidence; assess disruption to dependent healthcare workflows; and produce prioritized, dependency-aware recovery recommendations.

The research is incident-driven. Predictive failure detection, forecasting, and anomaly detection are explicitly outside the core scope unless a future decision record changes that boundary.

## Data and safety boundaries

- Use synthetic healthcare workloads and data only.
- Never request, store, process, or require real patient information.
- Never connect to production hospital infrastructure or production telemetry.
- Keep simulation, experiment, and generated artifacts clearly separated from source code.

## Architecture and implementation

- Prefer small, cohesive modules with explicit interfaces and a modular Python package layout.
- Keep planned components separate from implemented components and record meaningful design choices in `docs/`.
- Do not add databases, cloud infrastructure, Kubernetes, or service orchestration until a checkpoint explicitly requires them.
- Avoid unnecessary dependencies, speculative abstractions, and placeholder business logic.
- Do not present mock functionality, sample outputs, or synthetic demonstrations as real analytical results.

## Engineering and testing conventions

- Target Python 3.11 or 3.12 unless a documented decision says otherwise.
- Use formatting, linting, typing, and test tooling only when justified by the current checkpoint.
- Add focused automated tests for implemented behavior and keep tests deterministic.
- Run the relevant tests before claiming they passed; distinguish unrun checks from successful checks.
- Preserve reproducibility: pin or constrain dependencies in project configuration, document commands, use deterministic seeds where applicable, and avoid environment-specific assumptions.

## Persistent engineering protocol

- Before editing, inspect the relevant repository files, interfaces, callers,
  dependencies, schemas, tests, and existing workspace changes. Reuse existing
  abstractions, assess cross-module impacts, preserve compatibility, and avoid
  unrelated changes.
- Add focused regression tests for changed behavior. Do not claim tests passed
  when they were unavailable or not executed; clearly distinguish validation
  performed in the agent environment from validation the user must run.
- Protect research integrity: prevent temporal and train/test leakage, preserve
  raw artifacts, keep ground truth and experiment configuration separate from
  model inputs, and never fabricate results, telemetry, coverage, or benchmarks.
- Prefer the smallest maintainable change that fits the current architecture.
  Do not add speculative dependencies, duplicate abstractions, placeholder
  business logic, or mock functionality presented as real functionality.
- Completion reports must summarize changed files, integration impacts, data
  contracts, assumptions, unresolved risks, validation performed, and exact
  commands the user can execute.
- The user is responsible for dependency installation, live experiments,
  Docker and other infrastructure operations, tests unavailable in Codex,
  Git commits, and Git pushes. Do not perform those actions unless explicitly
  authorized by a later instruction.

## Repository and workflow rules

- Preserve unrelated workspace content and inspect existing changes before editing.
- Do not fabricate benchmark results, model quality, incident outcomes, or deployment claims.
- Do not install dependencies, start infrastructure, create Git commits, push changes, or configure remotes unless the user explicitly asks in a later instruction. These actions remain the user's responsibility for this checkpoint.
- Keep generated datasets, model artifacts, secrets, caches, and temporary files out of version control.
