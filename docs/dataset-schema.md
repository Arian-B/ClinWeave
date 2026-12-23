# Checkpoint 1.5 dataset artifact schema

Dataset campaigns are written below `artifacts/datasets/<campaign-id>/`. A
campaign executes incidents sequentially. A completed incident is not executed
again when `--resume` sees a completed `metadata/collection_metadata.json`.

```text
<campaign-id>/
  campaign_manifest.json
  scenarios/<scenario-id>/
    ground_truth/
      incident_manifest.json
    observations/
      workflow_results.json       # complete execution record from the runner
      workflow_observations.json  # observation-only copy for future features
    raw_telemetry/
      baseline/{prometheus,tempo,loki}.json
      fault-active/{prometheus,tempo,loki}.json
      recovery/{prometheus,tempo,loki}.json
    metadata/
      baseline.json
      fault-active.json
      recovery.json
      collection_metadata.json
      data_quality.json
```

`workflow_observations.json` contains phase boundaries, workflow names,
statuses, durations, errors, and run-scoped correlation IDs. It does not contain
fault type, target service, severity, phase configuration, or injected-failure
labels. `incident_manifest.json` is the separate ground-truth record and is not
an analytical feature source.

The three files under each `raw_telemetry/<phase>/` directory are the unmodified
JSON responses returned by the configured Prometheus, Tempo, and Loki APIs.
Loki requests are filtered by the phase's correlation IDs. Trace IDs found in
those log bodies are used to retrieve Tempo traces. Prometheus uses a bounded
range query for ClinWeave request and error counters. Collection metadata records
query limits, attempts, ingestion wait, missing data, and incomplete traces.

Quality status is `complete` only when workflow observations and all three
telemetry signals are present with non-empty content and no incomplete traces.
`partial` means the raw result is retained but one or more quality issues must
be handled explicitly by later research code. No missing telemetry is fabricated.


## Checkpoint 1.6 graph dataset output

The offline graph builder writes to `graph_dataset_1_6/` by default:

```text
graph_dataset_1_6/
  dataset_manifest.json or quality_summary.json
  feature_schema.json
  scenarios/<scenario-id>/
    snapshots/<timestamp-window>.json
    labels/supervised_labels.json
    quality/data_quality.json
```

Each snapshot contains a half-open UTC window, a NetworkX-compatible directed
graph representation, `edge_index`, observed node IDs, node features and edge
features. Each feature has a corresponding boolean in `feature_mask`; missing
measurements are `null` and are never replaced with zero. `metadata` records
counter resets and the source phase for audit purposes, but phase names and
labels are not in the feature vectors.

Node features are Prometheus-counter request rate and status/error rate when
those counters are observable, separate SERVER-span request/error rates,
mean/p50/p95 latency, trace count, span count, and log-derived error frequency.
SERVER-span rates are explicitly fallback/provenance-bearing measurements; they
do not overwrite missing Prometheus features. Edge features are observed call
count, mean CLIENT-span latency, and failure rate where an HTTP status is
available. All missing values retain a false `feature_mask`.

Counter deltas use samples bracketing each half-open window, including a
nearest sample within a one-second boundary-alignment tolerance. This accounts
for the 5-second Prometheus scrape and 10-second OTLP metric export cadence
without turning sparse data into zero. An error rate is an explicit zero only
when an observed request counter exists and either an error counter delta is
zero or the error counter series is absent under the known counter semantics.
The node's `feature_provenance` field records which case applies; unavailable
measurements remain `null`.

Baseline-relative delta and ratio features use only prior baseline snapshots.
The first baseline snapshot has no future-derived baseline and therefore has
masked relative features. The separate `labels/supervised_labels.json` contains
fault activity and ground-truth incident labels; it is not loaded into graph features.
