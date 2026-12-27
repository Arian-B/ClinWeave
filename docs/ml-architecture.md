# ClinWeave ML data contract — Checkpoints 2.1B–2.1D

This document defines the framework-independent contract between the existing
`1.7.3` graph snapshot artifacts and future statistical, XGBoost and
GATv2+GRU RCA implementations. It does not install tensor frameworks, train
models or perform final-dataset fitting.

## Boundaries

The adapter consumes only offline graph snapshot JSON and campaign split
metadata. It does not read raw telemetry, the expected dependency manifest or
fault-control data. The expected dependency manifest remains an evaluation
reference and never supplies graph edges.

Qualification artifacts can be used to validate this contract. They are never
training-eligible. A future training preparation command must load both the
split manifest and its campaign manifest and require `campaign_purpose=final`.

## Stable service inventory

The versioned inventory is defined in `src/clinweave/ml/inventory.py`:

| Index | Service |
| ---: | --- |
| 0 | `auth` |
| 1 | `billing` |
| 2 | `ehr` |
| 3 | `gateway` |
| 4 | `lab` |
| 5 | `pharmacy` |
| 6 | `records-store` |

The inventory supplies identity and ordering only. It contains no topology.
Every loaded snapshot has seven nodes. A service absent from the source graph is
materialized with null values, false feature masks and
`observed_node_mask=false`.

## Snapshot contract

`graph_loader.py` converts one snapshot into a dependency-free
`MLGraphSnapshot`:

```text
nodes:       tuple[NodeFeatures, 7]
node.values: tuple[float | null, 30]
node.masks:  tuple[bool, 30]
edges:       tuple[EdgeFeatures, E_t]
edge.values: tuple[float | null, 9]
edge.masks:  tuple[bool, 9]
edge_index:  tuple[(source_index, target_index), E_t]
timestamps:  window_start_utc, window_end_utc, analysis_cutoff_utc
```

The 30 node channels are the ten existing base features followed by their
`baseline_delta_` and `baseline_ratio_` variants. The nine edge channels are
the three existing edge features followed by their baseline-derived variants.

Values and masks are separate. A null value with a false mask means that a
measurement was unavailable; it is not a measured zero. An observed directed
edge is copied only when it exists in the source snapshot. Missing edges are
not inferred, and isolated nodes remain in the seven-node inventory.

The loader rejects unknown services, duplicate nodes, index mismatches,
malformed edge indices, duplicate directed edges, feature-name drift,
inconsistent masks and invalid timestamps. It does not expose `phase`, scenario
identifiers, fault configuration or any other ground-truth metadata through the
model-input object.

## Temporal compatibility

`MLGraphSnapshot` retains UTC timestamps and supports variable-length sequences
without padding at this layer. A future sequence adapter may construct a list
of graph records such as:

```text
time step t:
  node values       [7, 30]
  node masks        [7, 30]
  observed nodes    [7]
  edge index        [2, E_t]
  edge values       [E_t, 9]
  edge masks        [E_t, 9]
```

The edge set may differ at each time step. A later PyG adapter should preserve
this as a list of per-timestep graph records rather than creating a static
union of all observed edges.

## Labels and split contract

`SupervisedLabel` is separate from `MLGraphSnapshot`. It may contain the target
service index and offline fault labels for evaluation, but it must never be
concatenated into node or edge features.

`split_loader.py` validates:

- incident-level rather than snapshot-level partitioning;
- exactly 63 train, 21 validation and 21 test incidents;
- unique incident IDs with no partition overlap;
- the requirement that all windows from an incident share one partition;
- explicit exclusion of `pilot-001`; and
- campaign purpose from the campaign manifest.

Qualification manifests may be checked with
`allow_qualification_schema=True`, but the returned contract is always marked
`training_eligible=false`. The default path rejects qualification data.

## Leakage controls for the next checkpoint

The future sequence builder must create RCA samples at 20, 40 and 60 seconds
using only observations at or before each sample cutoff. It may use historical
baseline context, but it must exclude recovery telemetry after the cutoff,
phase labels, fault type, severity, correlation IDs, run IDs and target labels.
Normalization statistics and missing-value imputers must be fitted using the
training partition only, preferably from pre-incident baseline observations.

The offline phase boundaries and labels are used to segment and evaluate the
research dataset. They are not oracle inputs to future live RCA inference.

## Checkpoint 2.1C causal sample construction

`src/clinweave/ml/samples.py` constructs `CausalRCASample` records for the
20-, 40- and 60-second evaluation horizons. The caller supplies an operational
incident trigger. In controlled offline experiments this is the recorded
incident-start timestamp; the sample builder does not inspect or require a
ground-truth phase label.

Each sequence contains the latest available up-to-three baseline snapshots
whose window ends at or before the trigger, followed by chronologically ordered
incident snapshots beginning at the trigger. Incident windows must cover the
requested horizon contiguously. Every selected window end and analytical
cutoff must be no later than that horizon's cutoff. Missing windows, gaps,
overlaps, duplicate IDs and out-of-order input are reported as explicit quality
failures. No snapshots are synthesized to fill a gap.

Recovery observations are excluded because the sequence is bounded by the
externally supplied trigger and requested cutoff; the builder never reads the
offline phase field. This is intentionally compatible with live inference,
where an operational trigger is available but oracle phase boundaries are not.

The model-input portion of a sample is only the ordered tuple of
`MLGraphSnapshot` objects. Incident identity, partition, trigger, cutoff,
selected snapshot IDs and labels are held in `SampleMetadata` and the separate
`SupervisedLabel`. `leakage_audit.py` checks chronology, future-window and
future-analysis-cutoff exclusion, partition assignment, duplicate samples and
label isolation.

Short baseline history is supported and reported as a warning. A sequence may
therefore contain between zero and three baseline snapshots, followed by the
available incident history.

## Checkpoint 2.1D normalization and numeric encoding

`normalization.py` fits `NormalizationStats` only from distinct pre-trigger
baseline snapshots referenced by training-partition samples. The split
manifest must be a final, training-eligible campaign. Validation, test and
qualification samples raise an error; incident and recovery snapshots are not
visited by the fitter. Baselines reused by the 20/40/60-second samples are
deduplicated by incident and snapshot ID. Fitted statistics record source
incident IDs, the deduplicated snapshot count, feature ordering, schema and
inventory versions, and fitting scope.

Each finite observed feature is centered by its median. Scale is
`1.4826 * median(abs(x - median(x)))`; a positive IQR-based scale is used when
MAD is zero, and constant or near-zero features use scale `1.0`, yielding zero
for their centered values. Features with no valid training observations retain
`fitted=false`, median `0`, scale `1`, and are encoded as zero with an
effective mask of false. Non-finite observations are never used. Raw masks and
per-feature statistic availability remain available outside model arrays.

`encoding.py` remains standard-library only and returns deterministic nested
Python tuples:

```text
node_values          [7, 30]       normalized values
node_masks           [7, 30]       effective availability masks
node_features        [7, 60]       values followed by 0/1 masks
observed_node_mask   [7]
edge_index           [2, E_t]      source row followed by target row
edge_values          [E_t, 3]      base edge channels
edge_masks           [E_t, 3]
edge_features        [E_t, 6]      base values followed by 0/1 masks
```

Normalization retains statistics for all nine graph edge channels, while the
2.1D model-ready edge array intentionally exposes the three base edge channels
and their masks at the requested `[E, 6]` size. Derived edge channels remain
available for a later explicitly versioned adapter. Empty edge sets are
encoded as `((), ())`; no edge or graph step is fabricated. Sequences remain
variable length.

Timestamps, incident IDs, split membership, cutoff metadata and
`SupervisedLabel` remain outside numeric arrays. Labels, fault type, severity,
phase, correlation IDs, run IDs and ground-truth metadata are never feature
columns. The contract supports statistical RCA and XGBoost row adapters as
well as a future per-timestep PyTorch Geometric graph adapter.
