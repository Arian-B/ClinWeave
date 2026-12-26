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
      raw_artifact_hashes.json       # immutable canonical raw-artifact digest map
      recollections/<attempt-id>.json # metadata for a telemetry recollection only
    recollections/<attempt-id>/       # optional, never overwrites canonical raw data
      raw_telemetry/<phase>/*.json
      metadata/<phase>.json
      metadata/collection_metadata.json
      metadata/data_quality.json
```

`workflow_observations.json` contains phase boundaries, workflow names,
statuses, durations, errors, and run-scoped correlation IDs. Phase records also
contain configured duration, monotonic elapsed duration, duration deviation,
bounded overrun status, deadline wait, workload activity start/end and any
phase error. It does not contain fault type, target service, severity, or
injected-failure labels. `incident_manifest.json` is the
separate ground-truth record and is not an analytical feature source.

The three files under each `raw_telemetry/<phase>/` directory are the unmodified
JSON responses returned by the configured Prometheus, Tempo, and Loki APIs.
Loki requests are filtered by the phase's correlation IDs. Tempo is searched
independently by the `clinweave.correlation_id` span attribute; trace IDs found
in those exact phase log bodies remain a compatibility supplement. Prometheus
uses a bounded range query for ClinWeave request and error counters. Collection
metadata records query limits, attempts, ingestion wait, original phase
boundaries, telemetry-only padded query boundaries, missing data, per-modality
coverage, discovery/retrieval failures, and incomplete traces. The padded
telemetry range is never an analytical feature window.

Execution completion and telemetry quality are separate. `execution_status` is
`complete` only when the runner produced baseline, fault-active, and recovery
observations with actual UTC boundaries. `telemetry_quality_status` is
`complete` only when every phase has all three raw signals, all discovered
workflow correlation IDs have matching Loki bodies and non-empty Tempo traces,
no trace retrieval failed, and no configured query limit truncated IDs.
`dataset_eligible` is true only when both statuses are complete. The thresholds
are recorded in `acceptance_policy` (`min_log_coverage`, `min_trace_coverage`,
`allow_telemetry_truncation`, and `max_collection_attempts`) and are configurable
at collection time. A failed or partial phase remains raw and is reported; it is
never silently promoted or filled with fabricated telemetry.

Tempo retrieval deduplicates independently discovered IDs, fetches them in
bounded batches, records the selected/collected counts and explicit
truncated/failed ID lists. Loki queries also record correlation-ID truncation.
Tempo trace IDs are canonicalized as lowercase, 32-character hexadecimal
values before deduplication. This handles equivalent search results that differ
only by omitted leading zeroes. Raw responses remain immutable; collection
quality records `raw_trace_count` and `duplicate_trace_count`, while offline
graph loading applies the same canonicalization so duplicate payloads cannot
inflate trace, span, or edge features.
Collection retries are bounded by
`max_collection_attempts` and the ingestion wait deadline. `--recollect-partial`
stores a new attempt under `recollections/<attempt-id>/` for an already completed
execution; it never reruns the incident or overwrites canonical raw artifacts.
An interrupted or failed scenario can be resumed as an execution, while a
completed scenario with poor telemetry is recollected separately.


## Checkpoint 1.6/1.7.2/1.7.3 graph dataset output

The offline graph builder writes to `graph_dataset_1_7_3/` by default:

```text
graph_dataset_1_7_3/
  dataset_manifest.json or quality_summary.json
  feature_schema.json
  scenarios/<scenario-id>/
    snapshots/<timestamp-window>.json
    labels/supervised_labels.json
    quality/data_quality.json
```

The graph schema version is `1.7.3` and is compatible with campaign metadata
versions `1.7`, `1.7.2`, and `1.7.3`. Each snapshot records
`boundary_provenance=offline_workflow_observation_artifacts`, and its phase
boundaries and supervised labels are ground truth for offline evaluation only.
They are not information available to a live RCA process; the snapshot's
`analysis_cutoff_utc` is the causal information boundary for model inputs and
is never later than that snapshot's own `window_end_utc`.
Full windows are constructed independently inside each actual phase. Residual
durations shorter than the configured window and gaps between phases are
recorded in `graph_window_audit` and skipped. No transition or `phase=None`
snapshot is produced. Incomplete incident directories produce an `incomplete_input` quality report
instead of being treated as a valid empty graph (or can fail the build with
`--fail-on-partial`).

Each snapshot contains a half-open UTC window, a NetworkX-compatible directed
graph representation, `edge_index`, observed node IDs, node features and edge
features. Each feature has a corresponding boolean in `feature_mask`; missing
measurements are `null` and are never replaced with zero. `metadata` records
counter resets and the source phase for audit purposes, but phase names and
labels are not in the feature vectors.

Scenario phase observations require both the configured monotonic duration and
the recorded UTC elapsed duration. After the monotonic deadline, the runner
uses a real-time UTC guard bounded by `max_phase_overrun_seconds`; it records
`actual_elapsed_utc_seconds`, `utc_duration_deviation_seconds`, and
`utc_guard_wait_seconds`. A phase that still falls short is marked invalid and
is not promoted to a valid dataset phase. No timestamp is extended in software.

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

## Checkpoint 1.7 campaign metadata

The balanced campaign adds these files at the campaign root:

```text
<campaign-id>/
  campaign_manifest.json           # immutable 105-incident plan and progress
  experiment_split_manifest.json  # incident-level train/validation/test strata
  campaign_summary.json            # execution and telemetry audit summary
  scenarios/<scenario-id>/metadata/raw_artifact_hashes.json
```

The split manifest contains 63 training, 21 validation, and 21 testing
incidents. Each of the 21 service/fault strata contains exactly 3/1/1
incidents in those partitions. `pilot-001` is explicitly excluded. A plan item
contains service, fault type, repetition, split, deterministic scenario/run
identifiers, workload rate, severity, and seed. These are experiment metadata
and ground-truth labels, not analytical features.

Campaign execution records per-incident verified fault timestamps, workload
requested/observed/successful/failed counts, phase telemetry status and
coverage, and scenario execution failures. Completed raw telemetry is retained
under the existing incident directory and is not rerun during resume. Partial
or missing telemetry is reported, never fabricated.
