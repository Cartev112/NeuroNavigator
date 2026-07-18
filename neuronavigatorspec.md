# Technical Implementation Specification

## NeuroState Navigator: Foundation-Model EEG Event Discovery, Retrieval, and Transition Mapping

## 1. Project definition

### 1.1 Objective

Build an **offline EEG exploration system** that uses a frozen EEG foundation model to transform continuous EEG into a latent neural-state trajectory, then:

1. detects transitions without using labels;
2. segments recordings into coherent episodes;
3. retrieves morphologically and semantically similar episodes across subjects;
4. discovers recurring latent states;
5. builds a graph describing how those states transition over time;
6. exposes the results through an interactive EEG browser.

The primary foundation model will be **LuMamba-Tiny**, using the released mixed LeJEPA–reconstruction checkpoint with 300 SIGReg projection slices:

```text
LuMamba_LeJEPA_reconstruction_300slices.safetensors
```

LuMamba is a good fit because its learned-query channel unification accepts heterogeneous electrode layouts, while its bidirectional Mamba backbone returns a temporally resolved latent sequence. The released model has six channel queries, a 64-dimensional query embedding, two bidirectional Mamba blocks, and approximately 4.1–4.6 million parameters. ([Hugging Face][1])

### 1.2 Research thesis

The project tests:

> Can a pretrained EEG foundation model act as a general metric space for discovering, retrieving, and modeling transitions between neural states across subjects and recording datasets?

This is not another “foundation model + classifier head” project. The foundation model is used as:

[
\text{temporal feature extractor}
+
\text{cross-montage coordinate system}
+
\text{similarity representation}.
]

### 1.3 Proposed system name

**NeuroState Navigator**

Alternative paper title:

> *Foundation-Model Latent Trajectories for Unsupervised EEG Event Discovery and Cross-Subject Retrieval*

### 1.4 Scope boundaries

Version 1 is:

* offline, not streaming;
* exploratory, not diagnostic;
* frozen-backbone;
* seizure-centered for quantitative evaluation;
* label-free during segmentation, clustering, and retrieval construction;
* label-aware only during validation and evaluation.

Version 1 is **not**:

* a seizure forecasting system;
* a clinical decision tool;
* an end-to-end fine-tuned medical classifier;
* a raw-waveform generative model;
* a claim of discovered causal brain connectivity.

LuMamba’s model card explicitly states that it is a research model rather than a medical device and that local validation is necessary under cohort and device shifts. ([Hugging Face][1])

---

# 2. Deliverables

The coding agent must produce:

1. A reproducible preprocessing pipeline for EDF EEG recordings.
2. A pinned LuMamba integration layer exposing intermediate latent sequences.
3. A batched latent-trajectory extraction pipeline.
4. An unsupervised change-point and episode segmentation module.
5. Episode pooling and sequence-preserving representations.
6. A vector retrieval index with optional soft-DTW reranking.
7. Unsupervised state clustering and transition-graph construction.
8. A quantitative evaluation suite.
9. A Streamlit-based interactive browser.
10. CLI commands for every pipeline stage.
11. Unit, integration, and end-to-end tests.
12. Fully resolved configuration files and data manifests.
13. Reproduction instructions from raw data to final evaluation report.

---

# 3. Foundation-model integration

## 3.1 Upstream source

Use the official **BioFoundation** repository and pin it to a specific commit rather than tracking `main`.

Recommended initial commit:

```text
68bd7cc1f07239159d7b2406fdc5ad01423a45c0
```

The upstream repository uses Python 3.11+, PyTorch Lightning, Hydra, MNE, safetensors, and related dependencies. Its source is Apache 2.0. ([GitHub][2])

Include it as:

```text
third_party/BioFoundation/
```

using either:

* a Git submodule pinned to the commit; or
* a reproducibly downloaded source archive pinned by SHA-256.

Do not copy random fragments into the project without preserving attribution and commit provenance.

## 3.2 Weight handling and license constraints

The released weights use **CC BY-ND 4.0**. The model card permits use of unmodified weights and internal adaptation but prohibits redistributing modified checkpoints, adapters, LoRA weights, deltas, pruned models, or quantized derivatives. ([Hugging Face][1])

Therefore:

* never commit the checkpoint;
* download it separately;
* record its SHA-256;
* keep the LuMamba backbone frozen in the public version;
* train only separate project-owned components;
* do not redistribute any modified LuMamba parameters.

Store weights under:

```text
artifacts/checkpoints/lumamba/
```

which must be ignored by Git.

## 3.3 Model configuration

Instantiate the architecture with:

```yaml
patch_size: 40
num_queries: 6
embed_dim: 64
num_heads: 2
mlp_ratio: 4.0
drop_path: 0.0
exp: 2
num_blocks: 2
bidirectional: true
bidirectional_strategy: add
num_classes: 0
```

These values must match the released tiny checkpoint.

## 3.4 Required adapter

Create:

```text
src/neurostate/models/lumamba_adapter.py
```

The adapter must expose:

```python
encode(
    signal: Tensor[B, C, T],
    channel_locations: Tensor[B, C, 3],
) -> LatentBatch
```

where:

```python
LatentBatch:
    final: Tensor[B, S, 384]
    pre_mamba: Tensor[B, S, 384] | None
    block_outputs: list[Tensor[B, S, 384]]
    query_tokens: Tensor[B, S, 6, 64] | None
    attention: Tensor[B, S, 6, C] | None
```

The official `encode` method returns a sequence with shape:

[
[B,S,QE]=[B,S,384],
]

after channel cross-attention and bidirectional Mamba processing.

The adapter must not modify upstream weights. It may reproduce the public `encode` forward path to capture intermediate representations.

## 3.5 Representation layers

The following layer variants must be extractable:

1. **Channel-unified/pre-Mamba tokens**
2. **After Mamba block 1**
3. **After Mamba block 2**, the primary representation
4. **Query-level channel-unified tokens**
5. **Channel-query attention maps**

The final output is the default. Intermediate layers are required for ablations.

## 3.6 Why preserve query-level information?

Before flattening, the channel-unification module produces:

[
[B,S,Q,E]=[B,S,6,64].
]

The six learned queries provide separate soft summaries of the available electrodes. The upstream model cross-attends over channels and then flattens (Q\times E) before temporal modeling.

The project should retain query-level features for:

* interpretability;
* channel-sensitivity analysis;
* spatial fingerprint comparisons;
* diagnosing whether retrieval is driven by one query or distributed structure.

---

# 4. Dataset strategy

## 4.1 Primary dataset: CHB-MIT

Use the **CHB-MIT Scalp EEG Database** for primary development and evaluation.

The dataset contains:

* 664 EDF files;
* 129 files containing seizures;
* 198 annotated seizures in the current collection;
* 23 cases from 22 pediatric subjects;
* explicit seizure onset and offset annotations;
* approximately 42.6 GB uncompressed. ([PhysioNet][3])

Why CHB-MIT:

* continuous recordings rather than isolated trials;
* clinically meaningful temporal transitions;
* explicit event boundaries;
* enough repeated events for retrieval;
* open access;
* no known overlap with LuMamba’s TUEG pretraining corpus.

Labels are used only to evaluate discovered states.

## 4.2 External dataset: Siena Scalp EEG

Use the **Siena Scalp EEG Database** as an external, cross-dataset test set. It contains long EDF recordings and per-patient seizure lists, with approximately 20.3 GB of data. ([PhysioNet][4])

No hyperparameter may be selected using Siena.

Siena is used for:

* zero-shot retrieval;
* cross-dataset robustness;
* montage-shift evaluation;
* testing whether CHB-derived states transfer to adult recordings.

## 4.3 MVP data subset

For rapid iteration, create an MVP manifest containing:

* every CHB-MIT seizure-containing recording;
* one duration-matched non-seizure recording per subject;
* all annotated seizure intervals;
* at least 20 minutes of clean background per subject where available.

Do not begin by embedding the complete 42.6 GB dataset. Validate the full pipeline first.

## 4.4 Final dataset

After the MVP passes acceptance tests:

* process all CHB-MIT recordings;
* process all Siena recordings;
* preserve the complete temporal order within each original EDF;
* never concatenate discontinuous EDF files into a fake continuous recording.

---

# 5. Project repository

```text
neurostate-navigator/
├── README.md
├── LICENSE
├── pyproject.toml
├── uv.lock
├── .gitignore
├── .env.example
├── configs/
│   ├── config.yaml
│   ├── data/
│   │   ├── chbmit.yaml
│   │   └── siena.yaml
│   ├── model/
│   │   └── lumamba_mixed_300.yaml
│   ├── embedding/
│   │   ├── window_5s.yaml
│   │   └── stitching.yaml
│   ├── segmentation/
│   │   └── pelt_rbf.yaml
│   ├── retrieval/
│   │   └── temporal_pyramid.yaml
│   └── evaluation/
│       └── subject_disjoint.yaml
├── third_party/
│   └── BioFoundation/
├── src/neurostate/
│   ├── cli.py
│   ├── schemas.py
│   ├── reproducibility.py
│   ├── data/
│   │   ├── manifests.py
│   │   ├── chbmit.py
│   │   ├── siena.py
│   │   ├── annotations.py
│   │   ├── montage.py
│   │   ├── preprocessing.py
│   │   └── quality.py
│   ├── models/
│   │   ├── lumamba_adapter.py
│   │   ├── checkpoint.py
│   │   └── layer_capture.py
│   ├── embeddings/
│   │   ├── extract.py
│   │   ├── stitch.py
│   │   ├── pooling.py
│   │   ├── reduction.py
│   │   └── storage.py
│   ├── segmentation/
│   │   ├── change_scores.py
│   │   ├── pelt.py
│   │   ├── postprocess.py
│   │   └── episodes.py
│   ├── retrieval/
│   │   ├── features.py
│   │   ├── faiss_index.py
│   │   ├── soft_dtw.py
│   │   └── service.py
│   ├── clustering/
│   │   ├── hdbscan.py
│   │   ├── prototypes.py
│   │   └── transitions.py
│   ├── evaluation/
│   │   ├── boundaries.py
│   │   ├── retrieval.py
│   │   ├── clustering.py
│   │   ├── robustness.py
│   │   ├── leakage.py
│   │   └── reports.py
│   ├── api/
│   │   ├── app.py
│   │   ├── routes.py
│   │   └── models.py
│   └── visualization/
│       ├── eeg.py
│       ├── latent.py
│       └── graph.py
├── app/
│   └── streamlit_app.py
├── scripts/
│   ├── download_weights.py
│   ├── build_manifest.py
│   ├── run_mvp.sh
│   └── run_full_pipeline.sh
├── tests/
│   ├── unit/
│   ├── integration/
│   └── e2e/
└── artifacts/                 # Gitignored
    ├── checkpoints/
    ├── manifests/
    ├── processed/
    ├── embeddings/
    ├── indexes/
    ├── reports/
    └── logs/
```

---

# 6. Software stack

Use:

* Python 3.11
* PyTorch
* safetensors
* MNE
* NumPy
* SciPy
* pandas
* PyArrow/Parquet
* Zarr
* scikit-learn
* `ruptures`
* FAISS CPU or GPU
* `hdbscan`
* `tslearn` or a tested soft-DTW implementation
* NetworkX
* Plotly
* Streamlit
* FastAPI
* Typer
* Hydra/OmegaConf
* Pydantic
* pytest
* ruff
* mypy

Do not introduce a heavy distributed-data framework in version 1. Batched PyTorch DataLoaders and recording-level parallelism are sufficient.

---

# 7. Data contracts

## 7.1 Recording manifest

Store as `recordings.parquet`.

Required fields:

```text
dataset
recording_id
subject_id
session_id
edf_path
duration_seconds
original_sfreq
processed_sfreq
channel_names
channel_count
montage_type
annotation_path
has_seizure
split
file_sha256
```

## 7.2 Event manifest

Store as `events.parquet`.

```text
event_id
recording_id
subject_id
event_type
start_seconds
end_seconds
source_annotation
confidence
```

Initial event types:

```text
seizure
```

Derived evaluation intervals:

```text
preictal
ictal
postictal
interictal
transition
```

## 7.3 Window record

```text
window_id
recording_id
subject_id
start_sample
end_sample
start_seconds
end_seconds
quality_score
flat_channel_fraction
clipped_fraction
contains_annotation
latent_store_index
```

## 7.4 Episode record

```text
episode_id
recording_id
subject_id
start_patch
end_patch
start_seconds
end_seconds
duration_seconds
cluster_id
quality_score
vector_store_index
dominant_evaluation_label
label_overlap_fraction
previous_episode_id
next_episode_id
```

---

# 8. EEG preprocessing

## 8.1 Required model-domain preprocessing

Mirror LuMamba’s official processing as closely as possible:

1. convert signals to microvolts;
2. band-pass filter from 0.1–75 Hz;
3. notch filter at 60 Hz;
4. resample to 256 Hz;
5. use 5-second windows;
6. apply channel-wise normalization before encoder inference.

The upstream preprocessing code uses 5 seconds at 256 Hz and creates bipolar signals in microvolts.  The official fine-tuning configuration enables channel-wise normalization, implemented as per-window temporal mean subtraction and standard-deviation scaling.

## 8.2 Signal pipeline

For each EDF:

```text
read EDF
→ retain EEG channels
→ canonicalize channel labels
→ remove exact duplicates
→ convert to µV
→ band-pass 0.1–75 Hz
→ notch 60 Hz
→ resample to 256 Hz
→ validate finite values
→ generate aligned sliding windows
→ channel-wise z-score each window
→ encode with LuMamba
```

Use zero-phase filtering offline.

Never apply preprocessing separately based on seizure labels.

## 8.3 Channel handling

CHB-MIT contains bipolar derivations. Keep the native bipolar signals rather than attempting to reconstruct unavailable referential channels.

Canonicalize electrode aliases:

```text
T7 ↔ T3
T8 ↔ T4
P7 ↔ T5
P8 ↔ T6
```

Normalize labels to uppercase and remove prefixes/suffixes such as:

```text
EEG
-REF
-LE
-0
-1
```

Preserve the polarity of each bipolar derivation. Do not silently reorder `A-B` into `B-A`.

## 8.4 Bipolar channel coordinates

For a bipolar channel (A-B), use the midpoint of the two standard montage coordinates:

[
r_{A-B}=\frac{r_A+r_B}{2}.
]

This matches the coordinate strategy in the official BioFoundation helper for TUEG bipolar channels.

Implement a generalized coordinate resolver that:

1. parses both endpoints;
2. applies legacy aliases;
3. retrieves standard 10–05 positions through MNE;
4. calculates the midpoint;
5. fails explicitly if either endpoint is unresolved.

Do not substitute zero coordinates for unknown channels. Exclude unresolved channels and log them.

Minimum accepted channel count:

```yaml
min_channels: 8
```

## 8.5 Window definition

Use:

```yaml
sampling_rate: 256
window_samples: 1280
window_seconds: 5.0
patch_samples: 40
patches_per_window: 32
stride_samples: 320
stride_seconds: 1.25
stride_patches: 8
```

A stride of 320 samples is intentional: it is divisible by the 40-sample model patch size. This guarantees that overlapping windows share a common global patch grid.

At 256 Hz, each model patch spans:

[
40/256=0.15625\text{ seconds}.
]

## 8.6 Quality metadata

For each window compute:

* NaN or infinite fraction;
* flat-channel fraction;
* clipped-sample fraction;
* peak-to-peak amplitude;
* RMS per channel;
* line length;
* high-frequency power fraction;
* number of valid channels.

Define:

```text
quality_score ∈ [0,1]
```

Use quality as a retrieval filter, not as an automatic deletion rule, unless the window is invalid.

Invalid windows:

* nonfinite data after preprocessing;
* fewer than eight valid EEG channels;
* over 50% flat channels;
* empty signal;
* model output containing nonfinite values.

---

# 9. Latent trajectory extraction

## 9.1 Primary model output

For every 5-second window, extract:

[
H_w\in\mathbb R^{32\times384}.
]

The 384 features correspond to six 64-dimensional channel-query representations after bidirectional temporal modeling.

Use:

```text
final Mamba block output
```

as the primary latent sequence.

## 9.2 No temporal averaging at extraction time

Do not immediately collapse (H_w) into one vector. Preserve temporal tokens so that overlapping windows can be stitched into a recording-level trajectory.

## 9.3 Overlap-add latent stitching

Because LuMamba is bidirectional, a token’s representation depends on its surrounding 5-second window. The same absolute EEG patch therefore receives multiple representations from overlapping windows.

For each window token (j):

[
g=\frac{\text{window start sample}}{40}+j
]

is its global patch index.

Accumulate:

[
Z_g \leftarrow Z_g + w_j H_{w,j},
]

[
W_g \leftarrow W_g+w_j.
]

After all windows:

[
\bar Z_g=\frac{Z_g}{W_g}.
]

Use a nonzero edge-tapered weighting function:

```text
sqrt-Hann window clipped to a minimum weight of 0.1
```

Central tokens receive greater weight because they have more balanced bidirectional context. Edge weights must never be zero, or recording boundaries will be undefined.

Output per recording:

[
Z\in\mathbb R^{G\times384},
]

at approximately 6.4 latent samples per second.

## 9.4 Embedding storage

Store stitched trajectories as:

```text
Zarr float16: latent_final
Zarr float16: latent_pre_mamba, optional
Zarr float16: latent_block1, optional
```

Store:

* patch timestamps;
* total overlap weights;
* quality scores;
* local signal statistics.

Do not store attention maps for every patch. Recompute them on demand for selected episodes.

## 9.5 Dimensional reduction

Fit PCA using only training-subject patches.

Procedure:

1. sample at most 1,000,000 valid patch embeddings;
2. fit `StandardScaler`;
3. fit PCA;
4. retain 64 dimensions by default;
5. save scaler and PCA with configuration hashes.

Evaluate:

```yaml
pca_dimensions: [32, 64, 128]
```

Segmentation operates on PCA-reduced embeddings.

Retrieval must retain both:

* raw pooled 384-dimensional vectors;
* reduced normalized vectors used by the FAISS index.

---

# 10. Unsupervised state-transition detection

## 10.1 Inputs

Per recording:

[
Y=(y_1,\ldots,y_G),\quad y_t\in\mathbb R^{64}.
]

No clinical labels enter this stage.

## 10.2 Smoothing

Apply temporal Gaussian smoothing:

```yaml
sigma_seconds: 0.5
```

Evaluate:

```yaml
sigma_seconds: [0.0, 0.5, 1.0, 2.0]
```

Convert seconds to latent patch indices.

Do not smooth across EDF boundaries or invalid gaps.

## 10.3 Diagnostic change score

Compute a visible local change score for UI and debugging:

[
d_t=|y_t-y_{t-1}|_2.
]

Also compute a context-window two-sample score:

[
c_t=
\left|
\frac1L\sum_{i=t-L}^{t-1}y_i-
\frac1L\sum_{i=t}^{t+L-1}y_i
\right|_2.
]

Default:

```yaml
context_seconds: 5
```

These scores are diagnostic. They are not the sole segmentation algorithm.

## 10.4 Primary segmentation algorithm

Use `ruptures.Pelt` with RBF cost.

Configuration:

```yaml
algorithm: pelt
cost: rbf
min_segment_seconds: 2.0
jump: 1
penalty_multiplier: 4.0
```

Penalty form:

[
\text{penalty}=\beta\log(G).
]

Evaluate:

```yaml
penalty_multiplier: [1, 2, 4, 8, 16]
```

## 10.5 Long-recording processing

For recordings too long for a single kernel-cost computation:

* segment into 30-minute analysis blocks;
* add 2-minute overlap;
* run PELT independently;
* discard boundaries in overlap margins except from the block where they are central;
* merge boundaries within 2 seconds by retaining the higher change score.

## 10.6 Postprocessing

Apply:

1. minimum boundary separation: 2 seconds;
2. minimum episode duration: 2 seconds;
3. merge a short episode with whichever adjacent episode has the closer centroid;
4. maximum episode duration: 300 seconds;
5. split overlong episodes at the strongest internal change-score maximum;
6. never bridge invalid-data gaps.

## 10.7 Boundary confidence

For each boundary (b), define:

[
\text{confidence}(b)
====================

\frac{c_b-\operatorname{median}(c)}
{\operatorname{MAD}(c)+\epsilon}.
]

Store the standardized confidence.

---

# 11. Episode representations

Each discovered episode consists of a variable-length latent sequence:

[
E=(z_s,\ldots,z_e).
]

Implement the following representations.

## 11.1 Mean pooling

[
v_{\mu}=\frac1L\sum_t z_t.
]

Dimension: 384.

Use as the simplest baseline.

## 11.2 Statistical pooling

[
v_{\text{stat}}
===============

[
\mu(E)
\Vert
\sigma(E)
\Vert
\mu(|\Delta E|)
].
]

Dimension: 1152.

## 11.3 Temporal-pyramid pooling

Divide the episode into:

* one global bin;
* two half-episode bins;
* four quarter-episode bins.

Mean-pool each bin and concatenate:

[
v_{\text{pyramid}}\in\mathbb R^{7\times384}.
]

Then:

1. standardize;
2. PCA-reduce to 128 dimensions;
3. (L_2)-normalize.

This is the **primary index vector**.

Temporal-pyramid pooling retains rough evolution while yielding fixed-size vectors.

## 11.4 Sequence representation

For reranking, retain a downsampled sequence:

* transform patch embeddings to PCA-32;
* resample each episode to at most 128 temporal points;
* preserve original duration separately.

Sequence distance will use soft-DTW.

---

# 12. Retrieval system

## 12.1 Two-stage retrieval

### Stage 1: FAISS candidate generation

Build a cosine-similarity index using normalized 128-dimensional temporal-pyramid vectors.

Use:

```text
IndexFlatIP
```

initially. Move to HNSW or IVF only if index size requires it.

Retrieve the top 100 candidates.

### Stage 2: sequence reranking

Rerank the top 100 using:

[
D(q,c)=
\alpha(1-\cos(v_q,v_c))
+
(1-\alpha)\operatorname{softDTW}(S_q,S_c).
]

Normalize soft-DTW scores within the candidate set before combination.

Default:

```yaml
alpha: 0.5
soft_dtw_gamma: 1.0
```

Validate:

```yaml
alpha: [0.25, 0.5, 0.75, 1.0]
gamma: [0.1, 1.0, 10.0]
```

## 12.2 Retrieval filters

Support:

```text
exclude same episode
exclude same recording
exclude same subject
cross-dataset only
minimum quality score
duration-ratio bounds
cluster restriction
time-range restriction
```

Primary scientific evaluation must exclude the same subject.

Default duration ratio:

[
0.25 \leq \frac{\text{candidate duration}}{\text{query duration}}\leq 4.
]

## 12.3 Query modes

The system must support:

1. query by discovered episode;
2. manually select arbitrary time range;
3. query by annotated seizure;
4. query by cluster medoid;
5. query across a restricted gallery;
6. query from CHB-MIT into Siena.

## 12.4 Retrieval result payload

Each result includes:

```text
episode_id
similarity
vector_similarity
soft_dtw_distance
dataset
subject_id
recording_id
start/end time
duration
cluster
quality
evaluation label, hidden unless evaluation mode
raw EEG preview
latent trajectory preview
```

---

# 13. State discovery

## 13.1 Clustering

Cluster episode vectors using HDBSCAN.

Default:

```yaml
min_cluster_size: 20
min_samples: 10
metric: euclidean
cluster_selection_method: eom
```

Fit only on training subjects.

Assign validation/test episodes using approximate prediction or nearest cluster prototypes. Do not refit clusters on the test set for primary metrics.

## 13.2 Cluster prototypes

For each cluster compute:

* centroid;
* medoid;
* duration distribution;
* subject support;
* dataset support;
* mean quality;
* evaluation-label composition;
* average query-channel attention;
* nearest five representative episodes.

Use the medoid as the displayed prototype.

## 13.3 Visualization

Use UMAP only for visualization. Never use a two-dimensional UMAP embedding for:

* retrieval;
* clustering;
* metrics;
* transition estimation.

Visual points should be colored independently by:

* cluster;
* subject;
* dataset;
* seizure-state label;
* recording.

This is essential for detecting subject-driven clusters.

---

# 14. Transition graph

## 14.1 Graph definition

Each cluster is a graph node.

For consecutive discovered episodes (i\rightarrow j) in the same recording, increment:

[
N_{c_i,c_j}.
]

Estimate transition probabilities using Laplace smoothing:

[
P(j\mid i)=
\frac{N_{ij}+\alpha}
{\sum_k N_{ik}+\alpha K}.
]

Default:

```yaml
laplace_alpha: 1.0
```

## 14.2 Node attributes

```text
cluster size
median duration
duration quartiles
number of subjects
number of datasets
evaluation-label mixture
mean quality
medoid episode
```

## 14.3 Edge attributes

```text
transition count
transition probability
number of supporting subjects
median time to transition
latency quartiles
dataset breakdown
```

Suppress edges supported by fewer than three subjects in the default UI.

## 14.4 Query-centered transition view

For a selected episode, show:

* current latent state;
* most common preceding states;
* most common subsequent states;
* state dwell-time distribution;
* representative examples of each transition;
* whether the transition is common across subjects or subject-specific.

---

# 15. Explainability layer

For selected episodes only, rerun LuMamba to extract channel-query attention.

The upstream cross-attention returns query-to-channel attention maps, while the model’s helper exposes attention retrieval.

Display:

1. average attention per channel;
2. each query’s channel distribution;
3. temporal evolution of query-channel affinity;
4. differences between query and retrieved match;
5. channel-dropout sensitivity.

Do not label this as functional connectivity. Describe it as:

> encoder channel-attention or channel-contribution structure.

---

# 16. Evaluation protocol

## 16.1 Subject-disjoint splits

Use deterministic subject-level splits.

Suggested CHB-MIT split:

```text
train: 14 cases
validation: 4 cases
test: 5 cases
```

Account for repeated cases belonging to the same underlying subject. Never place the same person in more than one split.

Store the exact subject lists in configuration.

Run a secondary leave-one-subject-out evaluation if compute permits.

## 16.2 Evaluation labels

For each seizure interval ([t_s,t_e]), derive:

```text
preictal:  [t_s - 300 s, t_s - 30 s)
transition-to-ictal: [t_s - 30 s, t_s + 30 s]
ictal: [t_s, t_e]
postictal: (t_e, t_e + 300 s]
clean interictal: at least 30 minutes from any seizure
```

These boundaries are evaluation conventions, not claims about universal physiology.

Report results both with:

* coarse labels: seizure vs non-seizure;
* five-state labels above.

## 16.3 Segmentation evaluation

Evaluate discovered boundaries against seizure onset and offset.

Metrics:

* precision, recall, and F1 within ±1 second;
* precision, recall, and F1 within ±5 seconds;
* precision, recall, and F1 within ±10 seconds;
* mean absolute boundary error;
* false boundaries per hour;
* segmentation covering;
* onset recall;
* offset recall.

Report subject-macro averages.

## 16.4 Retrieval evaluation

Run two settings.

### Oracle episode retrieval

Queries and gallery intervals use ground-truth-derived episodes. This isolates representation quality from segmentation errors.

### End-to-end retrieval

Queries and gallery use discovered episodes. Assign labels by overlap only for evaluation.

Metrics:

* mAP@10, @20, @50;
* Recall@1, @5, @10;
* nDCG@10 and @20;
* mean reciprocal rank;
* number of unique subjects in top (K);
* cross-subject hit rate;
* cross-dataset hit rate.

The primary metric is:

```text
cross-subject mAP@20
```

## 16.5 Clustering evaluation

Metrics:

* adjusted Rand index;
* normalized mutual information;
* cluster purity;
* V-measure;
* fraction assigned to non-noise clusters;
* cluster stability under subject bootstrap;
* number of subjects represented per cluster.

Do not overinterpret silhouette score.

## 16.6 Transition evaluation

On held-out subjects:

* next-state top-1 and top-3 accuracy;
* negative log-likelihood of observed transitions;
* Brier score;
* comparison against unigram state frequency;
* comparison against “remain in current state” baseline;
* graph edge stability under bootstrap.

## 16.7 Subject-leakage analysis

Train separate frozen linear probes on episode vectors for:

1. physiological/event state;
2. subject identity;
3. dataset identity.

A useful representation should encode event state without being dominated by identity.

Report:

[
\text{state probe accuracy},
\quad
\text{subject probe accuracy},
\quad
\text{dataset probe accuracy}.
]

Also report retrieval after same-subject exclusion.

---

# 17. Required baselines and ablations

## 17.1 Signal baselines

Implement:

1. raw RMS, variance, line length, zero crossings;
2. Hjorth activity, mobility, and complexity;
3. Welch band powers;
4. spectral entropy;
5. relative band powers;
6. covariance tangent-space representation;
7. raw-signal PCA.

Use the same segmentation and retrieval machinery around each baseline where possible.

## 17.2 LuMamba checkpoint comparison

Evaluate all released objectives:

```text
LuMamba_ReconstructionOnly
LuMamba_LeJEPAOnly_128slices
LuMamba_LeJEPA_reconstruction_128slices
LuMamba_LeJEPA_reconstruction_300slices
```

The released repository currently includes all four checkpoints. ([Hugging Face][5])

This is scientifically important because the LuMamba paper reports that reconstruction yields more visibly clustered representations, while mixed LeJEPA–reconstruction improves cross-montage transfer. ([arXiv][6])

Primary hypothesis:

* reconstruction-only may perform better within CHB-MIT;
* mixed-300 may perform better across CHB-MIT and Siena.

## 17.3 Layer ablation

Compare:

* pre-Mamba;
* Mamba block 1;
* final block;
* mean of block 1 and final;
* query-level pooled features.

## 17.4 Pooling ablation

Compare:

* mean;
* statistical;
* temporal pyramid;
* soft-DTW without vector reranking;
* vector retrieval plus soft-DTW reranking.

## 17.5 Channel robustness

Evaluate:

* random 10% channel dropout;
* random 25% channel dropout;
* random 50% channel dropout;
* removal of temporal channels;
* removal of frontal channels;
* channel-order permutation;
* additive Gaussian noise;
* amplitude scaling;
* polarity inversion of one derivation.

Channel-order permutation should not affect output when locations and signals are permuted consistently.

---

# 18. Interactive application

## 18.1 MVP framework

Use Streamlit and Plotly.

Do not build a React front end until the research pipeline is stable.

## 18.2 Main screens

### Recording browser

Display:

* decimated multichannel EEG;
* seizure annotations;
* discovered episode boundaries;
* latent change score;
* cluster state over time;
* quality flags.

### Query-by-example

User selects a time range or episode.

Display:

* query EEG;
* top retrieved episodes;
* similarity breakdown;
* subject and dataset;
* raw EEG previews;
* latent trajectories;
* optional hidden evaluation labels.

### Latent state map

Display:

* UMAP;
* cluster filters;
* subject filter;
* dataset filter;
* click-to-open episode.

### Transition graph

Display:

* cluster nodes;
* weighted directed edges;
* dwell times;
* preceding/following distributions;
* medoid waveforms.

### Explainability view

Display:

* channel-query attention;
* scalp-position visualization;
* channel-dropout stability;
* comparison to a retrieved match.

## 18.3 Performance targets

After preprocessing and indexing:

* query candidate generation: under 100 ms;
* full reranking of 100 candidates: under 2 seconds;
* timeline loading: under 2 seconds;
* UI must not load full EDF data into browser memory;
* raw traces should be decimated or loaded by requested interval.

---

# 19. API contracts

Implement FastAPI endpoints even if Streamlit initially calls Python services directly.

```text
GET /records
GET /records/{recording_id}
GET /records/{recording_id}/timeline
GET /episodes/{episode_id}
GET /episodes/{episode_id}/neighbors
POST /query/range
GET /clusters
GET /clusters/{cluster_id}
GET /clusters/{cluster_id}/transitions
GET /episodes/{episode_id}/attention
GET /health
```

`POST /query/range` request:

```json
{
  "recording_id": "chb01_03",
  "start_seconds": 120.0,
  "end_seconds": 145.0,
  "k": 20,
  "exclude_same_subject": true,
  "cross_dataset_only": false,
  "rerank": true
}
```

---

# 20. CLI contracts

Use Typer.

```bash
neurostate download-data --dataset chbmit
neurostate build-manifest --dataset chbmit
neurostate preprocess --dataset chbmit
neurostate verify-model
neurostate extract --dataset chbmit
neurostate fit-reducer
neurostate transform-trajectories
neurostate segment
neurostate build-episodes
neurostate fit-clusters
neurostate build-index
neurostate build-transition-graph
neurostate evaluate
neurostate report
neurostate serve
```

Every command must:

* accept a Hydra configuration;
* be idempotent;
* write a completion marker;
* log input hashes;
* resume safely;
* refuse to reuse artifacts with mismatched configuration hashes.

---

# 21. Reproducibility

Each run must record:

```text
project Git commit
BioFoundation Git commit
checkpoint filename
checkpoint SHA-256
dataset version
raw-file hashes
configuration
random seed
Python version
PyTorch version
CUDA version
GPU model
subject split
PCA checksum
FAISS index checksum
```

Seed all relevant libraries.

Use:

```yaml
seed: 42
```

for the canonical run, with additional seeds:

```text
7, 23, 101, 2026
```

for stochastic clustering and robustness analysis.

Use subject-level bootstrap confidence intervals rather than treating millions of windows as independent observations.

---

# 22. Tests

## 22.1 Unit tests

Required:

* channel-name normalization;
* bipolar coordinate midpoint;
* legacy electrode aliases;
* annotation parsing;
* window alignment;
* patch-index mapping;
* overlap-add stitching;
* no zero stitch weights;
* pooling dimensions;
* soft-DTW symmetry where expected;
* transition-count correctness;
* subject-exclusion filters;
* configuration hashing.

## 22.2 Model integration tests

Using synthetic data:

* instantiate LuMamba;
* load checkpoint;
* verify no unexpected missing encoder keys;
* encode `[B,C,1280]`;
* confirm output `[B,32,384]`;
* confirm deterministic inference in `eval()` mode;
* confirm finite output;
* confirm channel permutation invariance when signals and coordinates are permuted together;
* confirm batch size 1 and batch size (>1).

## 22.3 Stitching test

Construct overlapping synthetic window embeddings whose token values equal their global patch indices.

After stitching, recover the original global sequence exactly within numerical tolerance.

## 22.4 End-to-end smoke test

Use:

* two subjects;
* one seizure recording each;
* one background recording each.

The smoke test must complete:

```text
EDF → preprocessing → embeddings → segmentation
→ episodes → index → retrieval → HTML report
```

in CI or a documented local test mode.

---

# 23. Milestones

## Milestone 0: model verification

Deliver:

* environment;
* checkpoint downloader;
* pinned upstream source;
* adapter;
* shape and determinism tests.

Acceptance:

```text
[B,C,1280] → [B,32,384]
```

with finite outputs.

## Milestone 1: data pipeline

Deliver:

* CHB-MIT manifest;
* annotation parser;
* channel normalization;
* bipolar coordinates;
* preprocessing;
* quality metrics.

Acceptance:

* ten recordings process without manual intervention;
* seizure intervals align visually with EDF traces;
* no silent channel dropping.

## Milestone 2: latent trajectory

Deliver:

* batched extraction;
* overlapping window stitching;
* Zarr storage;
* PCA fit/transform.

Acceptance:

* a one-hour recording produces a continuous latent trajectory;
* repeated extraction is numerically deterministic;
* trajectory timestamps map correctly to raw EEG.

## Milestone 3: segmentation

Deliver:

* PELT;
* postprocessing;
* boundary metrics;
* timeline visualization.

Acceptance:

* discovered boundaries render correctly;
* false boundaries/hour and onset recall are calculated subject-wise.

## Milestone 4: retrieval

Deliver:

* episode pooling;
* FAISS index;
* filters;
* soft-DTW reranking;
* retrieval metrics.

Acceptance:

* same-subject exclusion is enforced;
* top-20 retrieval works from CLI and API;
* oracle and end-to-end retrieval reports are separate.

## Milestone 5: clustering and transition graph

Deliver:

* HDBSCAN;
* prototypes;
* graph;
* held-out transition evaluation.

Acceptance:

* each edge records subject support;
* no transitions cross EDF boundaries;
* cluster medoids open in the recording browser.

## Milestone 6: interactive system

Deliver:

* Streamlit app;
* EEG timeline;
* query-by-example;
* latent map;
* transition graph;
* attention view.

## Milestone 7: scientific evaluation

Deliver:

* all LuMamba checkpoint ablations;
* signal baselines;
* robustness experiments;
* cross-subject metrics;
* Siena external evaluation;
* final report with bootstrap confidence intervals.

---

# 24. Optional phase: causal future-state prediction

Only begin after the offline system is complete.

LuMamba is bidirectional, so its patch embedding at time (t) can use future information inside the same 5-second window. It must not be treated as a causal real-time representation.

For forecasting, define each window embedding as available only at the **window end**.

Train a separate causal model:

[
(z_{t-k},\ldots,z_t)\rightarrow \hat z_{t+\Delta}.
]

Candidate:

```text
2-layer GRU
input dimension: 128
hidden dimension: 128
dropout: 0.2
```

Forecast horizons:

```text
10 seconds
30 seconds
60 seconds
```

Loss:

[
\mathcal L
==========

\lambda_{\text{MSE}}
|\hat z-z|*2^2
+
\lambda*{\cos}
(1-\cos(\hat z,z))
+
\lambda_{\text{state}}
\operatorname{CE}(\hat s,s).
]

Baselines:

* persistence;
* linear autoregression;
* transition matrix;
* HMM.

This phase should be described as **future latent-state prediction**, not seizure forecasting, unless a separate forecasting evaluation is performed with strict preictal definitions and leakage controls.

---

# 25. Critical implementation warnings

### Do not average away time immediately

The point of the project is the trajectory. Global mean pooling at encoder output would reduce the project to ordinary embedding classification.

### Do not cluster UMAP coordinates

UMAP is a visualization. Clustering must use normalized high-dimensional representations.

### Do not permit same-subject retrieval in the headline result

Otherwise the system may retrieve subject identity, electrode configuration, or recording conditions rather than event state.

### Do not tune on Siena

Siena is the external test set.

### Do not use overlapping windows across train/test splits

Split by subject before any fitted transformation or episode construction.

### Do not use annotations during segmentation

Annotations are allowed for hyperparameter selection on the validation split and for evaluation, not as model input.

### Do not interpret attention as connectivity

Channel attention is model attribution, not evidence of causal coupling.

### Do not redistribute adapted LuMamba weights

The released weight license prohibits it. Keep the backbone frozen and publish separate project components. ([Hugging Face][1])

### Do not claim novelty prematurely

The combination of latent segmentation, cross-subject retrieval, and transition memory is the novelty hypothesis. Conduct a focused literature review before using “first” or “never done before” in a paper.

---

# 26. Definition of project success

The project succeeds if it demonstrates all of the following:

1. LuMamba embeddings form a stable continuous trajectory over long EEG.
2. Unsupervised latent boundaries align with meaningful physiological transitions better than raw or PSD baselines.
3. A selected event retrieves corresponding events from other subjects above handcrafted-feature baselines.
4. Cross-dataset retrieval into Siena remains materially above chance.
5. The transition graph predicts held-out state transitions better than state-frequency baselines.
6. Retrieval is not primarily driven by subject identity.
7. The interactive system allows a researcher to move from an unfamiliar EEG segment to:

   * similar examples,
   * recurring latent states,
   * typical predecessor states,
   * and typical successor states.

The final scientific contribution should be framed around **using a foundation model as a temporal neural-state substrate**, not merely around the fact that LuMamba appears somewhere in the pipeline.

[1]: https://huggingface.co/PulpBio/LuMamba "PulpBio/LuMamba · Hugging Face"
[2]: https://github.com/pulp-bio/BioFoundation "GitHub - pulp-bio/BioFoundation · GitHub"
[3]: https://physionet.org/content/chbmit/1.0.0/?utm_source=chatgpt.com "CHB-MIT Scalp EEG Database v1.0.0"
[4]: https://www.physionet.org/content/siena-scalp-eeg/1.0.0/?utm_source=chatgpt.com "Siena Scalp EEG Database v1.0.0"
[5]: https://huggingface.co/PulpBio/LuMamba/tree/main "PulpBio/LuMamba at main"
[6]: https://arxiv.org/html/2603.19100v1 "LuMamba: Latent Unified Mamba for Electrode Topology-Invariant and Efficient EEG Modeling"
