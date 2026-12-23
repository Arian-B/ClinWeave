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
