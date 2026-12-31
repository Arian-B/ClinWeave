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

## Checkpoint 2.1E final integrity and preparation

`scripts/audit_ml_dataset.py` is the required gate for the final campaign. It
checks the canonical 105-incident plan and split, raw telemetry SHA-256
manifests, complete collection metadata, fault activation/cleanup evidence,
unique run/correlation scopes, the seven-service inventory, graph schema
`1.7.3`, exactly nine phase-contained snapshots per incident, chronology and
snapshot-level analytical cutoffs. Canonical graph directories must match the
plan exactly; qualification, pilot, and staged/failed attempt directories are
not accepted as dataset members. The audit returns aggregate counts and issue
codes only; it does not print feature or label values.

`scripts/prepare_ml_dataset.py` invokes that audit before doing any conversion.
It loads graph snapshots through `graph_loader.py`, uses the recorded offline
fault-active boundary only as the controlled-experiment incident trigger, and
builds one causal sample at each of 20, 40 and 60 seconds with
`build_causal_samples`. Recovery windows are not selected. A failure to build
any required sample is reported and aborts preparation; samples are never
silently dropped.

The expected output is an immutable directory with this shape:

```text
<output>/
  dataset_manifest.json
  quality_report.json
  normalization/training_baseline_stats.json
  train/samples/*.json
  validation/samples/*.json
  test/samples/*.json
  labels/{train,validation,test}/*.json
  {train,validation,test}/metadata/*.json
```

There are exactly 189/63/63 samples for train/validation/test. Each sample
file contains only the variable-length sequence of numeric graph steps:
`node_features [7,60]` (the separately retained `node_values [7,30]` and
`node_masks [7,30]`), `observed_node_mask [7]`, dynamic `edge_index [2,E_t]`,
`edge_features [E_t,6]` (with separate `edge_values [E_t,3]` and
`edge_masks [E_t,3]`), and UTC timestamps kept outside features. Incident IDs, partitions, cutoffs and
snapshot IDs are metadata. Target service, fault type, severity and other
supervised fields are in the separate label file and never in model arrays.

Normalization is fitted once, before validation/test encoding, from unique
pre-trigger baseline snapshots of the 63 training incidents only. The robust
median/MAD statistics are serialized with feature ordering, inventory and
fitting provenance, then reloaded before any split is transformed. Missing
values remain represented by masks; zero is an encoded placeholder only when
the corresponding mask says the measurement/statistic is unavailable.

The preparation command refuses an existing output or staging directory and
uses a temporary sibling followed by an atomic rename. A failed write leaves
the staging directory as recoverable evidence rather than altering source raw
telemetry, graph snapshots, campaign manifests or prior ML output.

This checkpoint does not fit statistics from the actual final campaign, run
the final conversion, install numerical/ML packages, create tensors, or train
models. The scripts and tests use synthetic fixtures; the PowerShell commands
in the README are the user-executed final validation/conversion sequence.

## Checkpoint 2.2A — Unified evaluation framework

`src/clinweave/ml/evaluation.py` is the single reader and evaluation boundary
for the prepared `2.1E-1` dataset. `PreparedDatasetReader` validates the
manifest, canonical inventory, feature dimensions, finite numeric values,
boolean masks, dynamic edge indices, sample identity, chronology, analytical
cutoffs, label alignment and incident-level partition membership. It returns
immutable dependency-free records (`PreparedSample`, `PreparedGraphStep` and
`PreparedLabel`); label and metadata fields are not part of graph input
arrays. Dynamic edge sets, isolated nodes, observed-node masks and variable
sequence lengths are retained exactly.

Test access is an explicit boundary: `load("test")` raises unless the caller
deliberately supplies `authorize_test=True`. This checkpoint does not load the
actual test features or labels, train a model or compute test performance.
Training and validation can be loaded for later model development, but every
evaluation call is horizon-specific and rejects multiple derived samples from
the same incident. Thus the three horizons are reported independently and
incident counts remain visible alongside sample counts.

`RCAOutput` requires seven finite scores in `inventory.py` order. Ranking sorts
descending score and resolves exact ties by stable service index. The shared
metrics contract reports top-1, top-3, mean reciprocal rank, macro precision,
recall and F1, a seven-by-seven target/prediction confusion matrix and
per-service support/TP/FP/FN metrics. `EvaluationResult` serializes these with
model identity, split, horizon, seed, configuration, schema version and
dataset provenance using deterministic JSON key ordering.

The optional ML environment is isolated in `requirements-ml-cpu.txt` and does
not alter the healthcare image. The recorded CPU-first compatibility set is
`torch==2.15.0+cpu`, `torch-geometric==2.8.1`, `numpy==2.5.5`,
`scipy==1.18.1`, `scikit-learn==1.10.0` and `xgboost==3.5.0`; the PyTorch CPU
package index is `https://download.pytorch.org/whl/cpu`. PyTorch 2.16 is not
used because it is incompatible with the locally verified PyG 2.8.1 setup.
No package installation is performed by this checkpoint.

## Checkpoint 2.2B — Statistical and graph RCA baselines

The baseline implementations in `src/clinweave/ml/baselines.py` consume only
the causal `PreparedSample` contract and return the shared `RCAOutput` of
seven finite scores in canonical inventory order. The latest graph step in a
20-, 40- or 60-second sample is the evidence available at that horizon's
cutoff; no later sequence step, phase label, recovery record or target field is
read.

The random reference creates a deterministic uniform permutation from a stable
digest of the configured seed and sample ID. Its theoretical references are
reported separately: top-1 `1/7`, top-3 `3/7`, and expected MRR
`(1 + 1/2 + ... + 1/7) / 7`. These values are not empirical dataset results.

The statistical score for service `i` is the weighted mean of available
absolute baseline-delta evidence:

```text
S_i = sum_k(w_k * |delta_i,k| * mask_i,k) / sum_k(w_k * mask_i,k)
```

The default groups are request rate, aggregate error rate, p95 latency and
log-error frequency. Server-span error rate is used only as a fallback when
aggregate error rate is masked. Raw channels and baseline-ratio channels are
not added to this score, preventing repeated counting of correlated derived
measurements. An unobserved node or a node with no available selected
measurements receives zero evidence with its mask preserved by the input
contract; zero is not interpreted as a measured healthy value.

The graph baseline starts with the statistical score and uses only the dynamic
`edge_index` from actual CLIENT/SERVER trace relationships. For an edge
`source -> target`, source is the caller and target is the callee, so downstream
callee evidence contributes upstream to the caller:

```text
G_source += decay * S_target * edge_factor
```

The default decay is `0.5` for one propagation step. A measured edge failure
rate can strengthen the factor; an edge with missing edge measurements still
represents an observed relationship and uses a documented neutral factor of
one, not a fabricated measurement. Empty and changing edge sets are accepted,
and isolated nodes retain their local statistical scores.

`scripts/run_baselines.py` is deliberately bounded and refuses test splits.
It loads only train and validation through `PreparedDatasetReader`, supports a
maximum incident count for smoke-sized runs, uses no parameter tuning, refuses
to overwrite an output directory, and serializes one
`EvaluationResult` per baseline, split and horizon plus a manifest containing
configuration and separate random-chance references. Any future parameter
selection must be performed using training and validation incidents only;
held-out test access remains a deliberate later evaluation action.

## Checkpoint 2.2C — XGBoost RCA ranking baseline

`src/clinweave/ml/xgb_baseline.py` adapts the prepared causal sample contract
to XGBoost ranking without changing graph construction or prepared artifacts.
`CandidateFeatureExtractor` emits one fixed-dimensional row per canonical
service containing latest masked node values, sequence summaries, temporal
deltas, historical baseline means, observed-node indicators and measured
incoming/outgoing edge summaries with masks.

Missing measurements are excluded from aggregates and represented by zero only
with an explicit mask column. Dynamic edge indices come exclusively from the
prepared trace-derived graph. Feature names contain no incident IDs, scenario
IDs, service names, fault fields, phase fields, split fields or target labels.

For every horizon, seven rows form one pairwise-ranking group with one relevant
row and six irrelevant rows. Models are fitted independently at 20, 40 and 60
seconds. The default CPU configuration is conservative and single-threaded.
A small deterministic configuration search uses incident-grouped
cross-validation inside training only. Validation is used for development
evaluation; the test partition is never loaded by the runner.

`XGBRankerRCA.predict()` returns seven finite raw ranking scores in inventory
order. These are not calibrated probabilities. Model directories contain one
JSON model per horizon plus a manifest with feature schema, selected
configurations, grouped-CV scores, provenance, fit timings and the explicit
non-probability contract. Reload validates the schema before inference.

The previously observed graph-statistical behavior that ranked `gateway` first
in 19 of 21 incidents at 60 seconds is preserved as an observed gateway bias.
It is not treated as a proven causal mechanism and is not modified by this
checkpoint.

## Checkpoint 2.3A — Temporal graph tensor preparation

`src/clinweave/ml/tensor_adapter.py` is the optional PyTorch/PyG boundary for
future GATv2-GRU work. It consumes only `PreparedSample` records after the
shared causal validator has checked window bounds, chronology, non-overlap,
trigger boundaries and analytical cutoffs. No raw telemetry, expected
dependency manifest or held-out test data is accessed.

For each causal step, the adapter creates:

```text
x                  [7, 60]       node values followed by availability masks
observed_node_mask [7]
edge_index         [2, E_t]      actual caller -> callee edges
edge_attr          [E_t, 6]      edge values followed by masks
```

Each sequence remains a tuple of time-step graphs, so dynamic topology and
variable baseline history are preserved. `collate_temporal_samples` batches
each time index with PyG `Batch.from_data_list`; offsets are managed by PyG
and a `time_padding_mask [B,T]` identifies absent padded time steps. Graph
objects also retain `graph_batch`, `service_index`, `observed_node_mask` and
edge masks. A padded time step has no graph object and is never confused with
an unobserved service node. Empty edge sets use `[2,0]` and `[0,6]` tensors;
no self-loops or reverse computational edges are added by this adapter.

Labels (`target_service_index`) and metadata (incident ID, split, horizon,
timestamps and cutoff) remain in a separate batch record. Absolute timestamps,
service names, fault labels, severity, phase labels and partition membership
are not tensor features. The adapter permits only train and validation samples
and defaults to rejecting test access through `PreparedDatasetReader`.

PyTorch and PyG are imported lazily. Healthcare services therefore remain
dependency-free from this optional execution boundary. The adapter is a data
contract only; it does not define or train GATv2, GRU, self-loops, reverse-edge
message passing or any RCA model.

## Checkpoint 2.3B — Edge-aware GATv2-GRU RCA model

`src/clinweave/ml/gat_gru.py` is the optional model boundary over the 2.3A
tensor contract. It imports PyTorch and PyTorch Geometric lazily; healthcare
service imports and dependency-free contract tests do not require the ML
environment. The model has not been trained on the final dataset by this
checkpoint, and it does not authorize or load the held-out test partition.

### Tensor flow and dimensions

For each real time step `t`, the adapter supplies:

```text
node x_t             [7, 60]   30 numeric channels + 30 availability masks
observed_node_mask   [7]
edge_index_t         [2, E_t]  observed source/caller -> target/callee edges
edge_attr_t          [E_t, 6]  3 edge values + 3 edge masks
```

The model concatenates the observed-node flag to `x_t` and projects the
61-dimensional input to hidden dimension `H` (default `H=32`). Feature-mask
and observed-node ablations zero only their respective input modality; they do
not reinterpret unavailable measurements as healthy values. A spatial step is

```text
r_i^t = W_in [x_i^t, observed_i^t]
m_i^t = GATv2(r^t, edge_index_t, edge_attr_t)
h_i^t = Dropout(LayerNorm(r_i^t + m_i^t))
```

The GATv2 layer uses two heads by default, averages the heads (`concat=False`),
uses six-dimensional edge attributes, and explicitly disables fabricated
self-loops. When a graph has no observed edges, `m_i^t` is zero and the
residual representation remains available for every service, including
isolated or unobserved nodes. No expected dependency manifest is read.

The sequence is then arranged as one chronological sequence per service:

```text
z_i^{1:T} = GRU(h_i^{1:T}),       z_i in R^H
score_i   = w^T z_i + b,          scores in R^7
```

The GRU is one shared layer over all services. `pack_padded_sequence` consumes
the adapter's true sequence lengths, so absent padded time steps do not update
hidden state. Dynamic topology is preserved because the GATv2 layer is called
independently for each time-indexed PyG batch. PyG offsets nodes between
incidents; no edge can cross an incident boundary. The output scores remain in
the canonical order `auth, billing, ehr, gateway, lab, pharmacy,
records-store` and are validated as finite values by the model wrapper.

`reverse_message_direction` is an explicit computational ablation: it flips
the edge index only inside message passing and does not change the observed
caller-to-callee graph stored in the batch. `use_spatial_encoder=False` and
`use_temporal_encoder=False` provide spatial/temporal ablation points without
adding separate model implementations. The current checkpoint does not add
experiment runners, hyperparameter search, calibration or performance claims.

The model wrapper returns raw logits for ranking, while `predict_outputs`
converts detached rows to the shared seven-score `RCAOutput` contract. It never
consumes sample IDs, service names, timestamps, phase labels, fault fields,
partition membership or supervised labels. Metadata and labels remain in the
`TensorTemporalBatch` sidecar for later evaluation only.

The synthetic smoke script performs one forward pass and backward pass on
variable-length train/validation-shaped fixtures. It is not a dataset result
and does not demonstrate RCA quality.

## Checkpoint 2.4 — Reproducible GATv2-GRU training pipeline

`src/clinweave/ml/training.py` and `scripts/run_gat_gru.py` provide the
training boundary for the optional model. The reader loads only `train` and
`validation`; no training, model selection, inference helper or test permits
the held-out partition unless a future explicit evaluation checkpoint adds a
separate authorization path. Every selected horizon has one sample per
incident, and every training fold is formed from whole incident IDs so the
20/40/60-second derived samples cannot cross fold boundaries.

### Objective and deterministic training

For a batch of causal temporal sequences, the supervised objective is ordinary
seven-class cross-entropy:

```text
L = - mean_b log softmax(score_b)[target_service_b]
```

The optimizer is AdamW. Gradients are clipped to a maximum norm of `1.0` before
each update. CPU execution uses a configured thread bound (default `1`),
deterministic PyTorch algorithms, a fixed seed and sorted sample IDs with no
implicit random batch shuffle. Dropout remains configurable in the model
configuration. Non-finite losses or gradient norms fail the run explicitly.

The bounded initial search is intentionally not a Cartesian grid:

| Candidate | Hidden | Learning rate | Dropout |
| --- | ---: | ---: | ---: |
| 0 | 16 | 0.001 | 0.1 |
| 1 | 32 | 0.001 | 0.2 |
| 2 | 32 | 0.003 | 0.1 |

Each candidate is evaluated with three deterministic, approximately
target-stratified incident folds made from training incidents only. Fold
early stopping monitors fold MRR with maximum 100 epochs and patience 15.
Mean fold MRR is the primary selection criterion; exact ties choose the lower
candidate index. The selected candidate is refit on all training incidents
using the median of its fold best epochs as the epoch budget. External
validation is evaluated only after refitting and never influences selection.

Fold allocation stratifies by `(target service, fault type)` where those labels
are available for controlled offline supervision. A single deterministic fold
cursor continues across strata instead of restarting at fold zero for each
stratum. This distributes singleton and sparse strata across folds, keeps fold
sizes within one incident where feasible, and produces 21 validation and 42
training incidents per fold for the planned 63-incident training partition
(21 service/fault strata with three incidents each). Invalid fold counts and
empty validation folds fail explicitly.

The prepared normalization statistics were fitted once on all training
baseline observations before this pipeline. They are reused unchanged inside
every internal fold. Consequently, the CV values are valid comparative
selection measurements under the frozen dataset contract, but they must not be
described as unbiased fold-preprocessed estimates. A future stricter study may
fit fold-local normalization, but that is outside this checkpoint.

### Artifacts and loading

Each complete output contains:

```text
<output>/
  experiment_manifest.json
  horizon-20s.json, horizon-40s.json, horizon-60s.json
  models/gatv2-gru-20s.pt, ...
  results/gatv2-gru-{train,validation}-{20,40,60}s.json
```

The state-dictionary checkpoints contain only primitive metadata and tensor
weights. `load_trained_model` uses CPU `weights_only=True` loading, validates
the training/model schema and horizon, reconstructs the declared architecture,
and then loads the state dictionary. `predict_with_trained_model` accepts only
train/validation `PreparedSample` objects and returns the shared seven-score
`RCAOutput` mapping.

The runner writes to a sibling `.tmp` directory, refuses existing outputs and
preserves incomplete staging evidence after errors or interruption. It reports
progress by horizon and epoch, and only promotes the final directory after all
three horizon models and train/validation result files have been written.

### Windows promotion and recovery

Preparation serializes all files with closed `Path.write_text` handles before
promotion. The final directory move uses `Path.rename`, not overwrite-capable
`Path.replace`, and retries only transient Windows sharing/access failures with
a bounded backoff. Existing destinations are rejected; a failed move leaves
the `.tmp` tree untouched.

`--finalize-staging` validates a complete staging tree without rebuilding
samples. It checks the passed quality report, exact split sample counts,
normalization statistics and the campaign/split/graph-schema provenance hashes
before attempting the same bounded no-overwrite promotion. It is safe to rerun
after a transient Windows lock is released.

## Checkpoint 2.5A — development audit and dependency-aware comparator

The development audit is implemented in `scripts/audit_ml_experiments.py`.
It reads only aggregate result JSON, experiment manifests and horizon metadata
from the existing baseline, XGBoost and GATv2-GRU runs. It verifies that all
three runs share the final campaign provenance, that train/validation counts
are 63/21 incidents for every horizon, that no artifact claims test access,
and that GATv2-GRU validation folds are disjoint and cover the 63 training
incidents. The report also serializes per-service metrics, gateway top-1
counts, train-minus-validation gaps, convergence summaries and feature-policy
checks. Existing reports are never overwritten. Historical artifacts do not
contain per-incident predictions, so paired incident analysis is explicitly
reported as unavailable.

The optional `--recompute` mode loads only `train` and `validation` through
the existing reader and runs the existing baseline, XGBoost and GATv2-GRU
checkpoints read-only. It never calls the test loader and does not write model
or dataset artifacts. Aggregate recomputation remains incident-count aware;
per-incident paired results require a future explicitly versioned prediction
serialization contract.

The original `GraphBaseline` / `graph-statistical` comparator remains
unchanged. `DependencyAwareBaseline` is a separate comparator. For a
candidate callee `i` with observed callers `j -> i`, it computes:

```text
L_i = existing masked local statistical evidence
C_i = min(cap, mean_j(L_j + edge_failure_weight * failure_rate_(j,i)))
D_i = local_weight * L_i + rootward_corroboration_weight * C_i
```

Only actual trace-derived edges in the current snapshot are used. Incoming
caller evidence is averaged, not summed, so node degree cannot create an
unbounded score. Evidence from a node's callees is not added to that node;
therefore a gateway with only downstream symptoms does not receive an
automatic propagated bonus. Missing edge failure measurements use no failure
term, and empty/dynamic graphs and isolated nodes remain valid.

The comparator can be included in a new, non-overwriting baseline experiment
with `scripts.run_baselines --include-dependency-aware`. Its parameters are
configuration metadata, not model inputs, and must be selected from training
incidents only if tuning is introduced later. The known gateway preference in
the historical graph-statistical validation result remains an observed bias,
not evidence of causality; existing results are preserved unchanged.

## Checkpoint 2.5B — controlled ablations

The ablation layer is an in-memory adapter over `PreparedSample`; it does not
rewrite normalized samples, graph snapshots or raw telemetry. Its modality map
is keyed by the declared `BASE_NODE_FEATURES` names in `contracts.py`. The two
baseline-derived channels for every base feature inherit that feature's
modality. An ablation clears excluded node values and masks, then rebuilds the
fixed-width `node_features` array. For a modality-removal control, the
`observed_node_mask` is recomputed from retained masks so availability from an
excluded signal cannot leak into the model.

| Variant | Input change | Architecture change |
| --- | --- | --- |
| `full-gatv2-gru` | none | reference control |
| `gru-only` | none | `use_spatial_encoder=False` |
| `gatv2-only` | none | `use_temporal_encoder=False`; final causal step is used |
| `without-edge-attributes` | edge indices retained; edge values/masks cleared | none |
| `without-application-logs` | log base and derived channels cleared | none |
| `without-traces` | trace channels cleared; all observed edges removed | none |
| `metrics-only` | log and trace channels cleared; all observed edges removed | none |

No expected dependency manifest is consulted. Removing the recurrent encoder
does not mean that all historical information is removed: baseline-relative
features and the preceding sequence remain available to the final-step
representation. The model still returns seven raw logits in canonical service
order, including for unobserved services.

`scripts/run_ablations.py` reads only train and validation samples and the
selected configuration plus refit epoch budget from
`artifacts/gat_gru_results/checkpoint-2-4-full`. Every variant is retrained
from scratch with the same incident membership, sorted batch order, seed
convention and per-horizon epoch budget. Thus results measure component
contribution under matched settings, not independently optimized variant
performance. Each output serializes source hashes, settings, architecture,
loss history, parameter count, runtime, aggregate metrics and paired
incident-level prediction records. Scores are not probabilities.

The output is immutable and train/validation-only:

```text
<output>/
  experiment_manifest.json
  comparative_report.json
  variants/<variant>/
    horizon-{20,40,60}s.json
    models/<variant>-{20,40,60}s.pt
    results/<variant>-{train,validation}-{20,40,60}s.json
    predictions/<variant>-{train,validation}-{20,40,60}s.json
```

An existing destination or staging directory fails fast, while an incomplete
staging tree is preserved as evidence. The ablation runner does not load the
held-out test partition and does not alter previous model or result files.

## Checkpoint 2.5B-R — deterministic final-refit protocol

The reproducibility correction is implemented in `training.py` as the shared
`final_refit_horizon` entry point. `train_horizon` calls it after the original
incident-grouped CV selection, while `train_fixed_horizon` (used by every
ablation) is a compatibility wrapper around the same function. The function
sorts training samples by stable sample ID, resets Python `random`, NumPy and
PyTorch RNG state using the recorded refit seed, applies the CPU thread and
deterministic-algorithm policy, and only then constructs the model and AdamW
optimizer. Consequently, unrelated RNG consumption before a refit cannot
change initialization or dropout masks.

The selected Checkpoint 2.4 configurations are not changed. The refit seed is
the existing `seed + 9000` convention and the frozen epoch budgets remain 22,
13 and 10 for 20, 40 and 60 seconds. CV is not repeated by refit-only mode;
`scripts.run_gat_gru --refit-only` reads and validates the completed
Checkpoint 2.4 horizon metadata and uses only its selected configuration and
budget. It never opens the held-out test partition.

Every fresh refit records protocol version `2.5B-R-1`, RNG reset policy,
actual training configuration, source manifest and horizon hashes, loss
history, parameter count, dataset provenance and a stable state-dictionary
fingerprint. The runners serialize train/validation prediction records and
verify that in-memory and safely reloaded checkpoints have identical scores,
canonical rankings and aggregate metrics. Existing Checkpoint 2.4 and 2.5B
directories remain historical evidence and are not rewritten.

The independent `scripts.audit_refit_parity` command compares the corrected
standalone refits with the corrected `full-gatv2-gru` ablation across all
horizons. It requires matching state fingerprints and exact train/validation
prediction records, in addition to matching frozen settings and budgets. This
is an equality audit, not a validation-based model selection step. The other
six ablations are still retrained from scratch with their explicit modality or
architecture transformations; the matched configuration policy does not
claim that those variants were independently optimized.

The protocol remains CPU-first and dependency-bound to the separate ML
environment. It does not install packages, inspect test features, alter raw or
prepared artifacts, or make validation performance claims for the held-out
test partition.

## Windows-safe experiment promotion

`scripts/experiment_promotion.py` centralizes promotion for the corrected
GATv2-GRU refit and ablation runners. A completed staging tree is promoted
only after its final manifest is complete and train/validation-only, all three
horizon metadata files and expected checkpoints exist, checkpoint SHA-256
hashes and recorded model state fingerprints match, result and prediction
records are present, reload-parity assertions are true, frozen source
configuration hashes still match, and dataset provenance is consistent.
The corrected refit budgets are checked as 22, 13 and 10 epochs for 20, 40
and 60 seconds. Ablation finalization validates all seven variants.

Promotion uses `Path.rename` with bounded retries for Windows sharing locks
(WinError 5/32 and equivalent permission/busy errors). A destination is
checked before every attempt and is never replaced. A failed or incomplete
staging directory is preserved. `--finalize-staging` runs validation and
promotion only; it does not load samples, access held-out test data, retrain,
delete incomplete evidence or regenerate artifacts. The existing
`incomplete_run.json` produced after a promotion-only failure is retained as
evidence when the final manifest and all required artifacts are otherwise
complete.

## Checkpoint 2.5C — frozen registry and authorized final evaluation

`src/clinweave/ml/model_registry.py` defines the versioned `2.5C-1` freeze
manifest. It records the canonical twelve model identities in inventory order,
source artifact paths and raw SHA-256 hashes, selected configurations, dataset
and incident-split provenance, training-baseline normalization provenance, the
code revision and the `2.5B-R` deterministic refit parity evidence. The
standalone full GATv2-GRU is the model counted in the registry; the identical
`full-gatv2-gru` ablation is recorded only as parity evidence and is not a
thirteenth configuration.

`load_and_verify_registry` re-hashes every model artifact and the prepared
dataset manifest before inference. It rejects missing or modified checkpoints,
duplicate/incomplete registries, unauthorized test claims and provenance drift.
The freeze operation reads manifests and model files only; it never opens
prepared test samples.

`scripts/evaluate_frozen_models.py` is the sole final test-evaluation boundary.
Its Python API and CLI require explicit authorization, then load the test
partition exactly once through `PreparedDatasetReader(...,
authorize_test=True)`. It performs inference only: no fitting, selection,
normalization refitting, threshold adjustment or training occurs. Every model
is evaluated independently at 20, 40 and 60 seconds with 21 unique incidents
per horizon. The 60-second result is the predeclared primary comparison and
20/40 seconds are secondary.

The result contract contains incident-level ranked services, raw seven-service
scores, runtime, model and dataset provenance, shared metrics, and Wilson 95%
intervals for top-1/top-3. Paired bootstrap comparisons resample incidents
within one horizon, so derived horizons from the same incident are never
treated as independent observations. JSON and Markdown reports explicitly
state the 21-incident synthetic-test limitation and the training-baseline
normalization caveat.

## Phase 3.1 — operational incident-driven RCA

`src/clinweave/rca/` defines the label-free operational inference boundary.
`IncidentInferenceInput` contains an external incident trigger, one of the
20/40/60-second horizons, an operational incident ID and causal graph windows.
It has no target service, fault type, severity, phase, experiment split or
fault-injection metadata. `OperationalInputAdapter.from_snapshots()` applies
the existing serialized `NormalizationStats` and `encode_snapshot()` contract;
already prepared numeric windows can be supplied through
`from_prepared_steps()`.

`ReplayAdapter` accepts only train or validation samples and discards their
supervised labels before constructing an operational input. It never accepts
the held-out split. `OperationalRCAEngine.from_registry()` calls the existing
hash-verifying registry loader, loads the frozen GATv2-GRU checkpoints or the
explicit XGBoost comparator, and performs inference without fitting or model
selection.

Results contain seven deterministically ranked services, raw uncalibrated
scores, model provenance, analytical cutoff, inference runtime and explicit
node/edge coverage and missing-measurement counts. Partial observation through
the requested horizon is reported as `quality_status=partial`; no missing
measurement or dependency edge is synthesized. The engine is not an API,
failure predictor or recovery executor. `scripts/smoke_rca.py` runs a bounded
train/validation replay only.

### Checkpoint 3.2 explainability contract

`InferenceExplanation` keeps a reference to the original ranking and adds
three structured sections: normalized telemetry evidence, fixed-candidate
occlusion attributions, and observed dependency evidence. Evidence records
include feature modality, window bounds, analytical cutoff, baseline and
incident availability, and nullable deviations. Missing values remain absent;
they are never treated as healthy zeros.

The modality mapping is derived from `FEATURE_MODALITIES`, including
baseline-derived channels through their declared base feature. Perturbations
clear values and masks, rebuild `[7,60]` node feature rows, and preserve
timestamps. Edge perturbations remove only observed edges. Work is bounded by
`ExplanationConfig` and deterministic for deterministic frozen inference.

Attributions report signed score and rank changes for a fixed original
candidate. They are explicitly model-sensitivity measurements, not causal
effects, calibrated probabilities, or cross-model score comparisons. The
current operational value contract is normalized, so explanations state that
physical units are unavailable. `scripts/smoke_rca.py --explain` emits the
result and explanation while retaining the train/validation-only access rule.

## Checkpoint 3.3 — live telemetry RCA adapter

`src/clinweave/rca/live.py` adds the bounded live collection boundary without
changing trained models or prepared data. `LiveRCAConfig` controls endpoint
URLs, HTTP timeouts, ingestion deadline, retry count, query padding, Tempo
batch limits and the number of historical 20-second windows. The collector
queries Prometheus, Loki and Tempo independently; Loki-derived trace IDs are
only supplemental to Tempo discovery. Modality request time is recorded
separately from total collection time.

The graph adapter constructs an in-memory baseline phase and an incident phase
from the raw query payloads, then uses the existing graph feature functions,
feature schema, causal window policy and training-fitted `NormalizationStats`.
The output has seven stable nodes per step, actual directed trace edges, node
and edge masks, observed-node availability and no labels. Collection padding
is never passed as an analytical window.

`LiveRCAService` returns `LiveRCAResult`, containing the existing inference
result, optional Checkpoint 3.2 explanation, graph-window audit, collection
quality/latency, workflow correlation evidence and observed dependency
evidence. Delayed or missing modalities are reported as partial quality, not
converted to healthy values. `scripts/live_rca.py` runs this path; it requires
the existing frozen registry and training-baseline normalizer but does not
authorize or load the held-out split.
