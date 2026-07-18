# NeuroState Navigator

**Personal EEG latent-state exploration, transition modeling, and query-by-example**

NeuroState Navigator is an offline research system for turning hours of an
individual's EEG into a navigable latent trajectory. The intended workflow is:

1. ingest a long, continuous EEG recording;
2. encode it as a temporally aligned foundation-model trajectory;
3. identify recurring latent regimes and the transitions between them;
4. let a user inspect those regimes without assigning labels in advance; and
5. support query-by-example search for physiologically similar intervals.

The long-term research question is not whether NeuroState Navigator can become a
seizure detector. It is whether a pretrained EEG representation can support
meaningful, personalized exploration of neural dynamics when the user does not
already know which states to look for.

CHB-MIT was selected as an initial validation environment because it contains long
recordings, repeated subjects, and independently annotated events that can test
whether the latent space preserves known physiological structure. Seizures are a
stress test and an external reference—not the product definition.

The current evidence is mixed but informative:

- **Representation and query are promising.** Frozen LuMamba embeddings support
  reproducible, above-chance seizure-related retrieval across held-out subjects.
- **State discovery is not yet validated.** The present
  PELT-to-HDBSCAN-to-transition-graph pipeline did not produce defensible episode
  boundaries or states.
- **The broader concept remains open.** Failure to align unsupervised boundaries
  with seizure annotations does not establish that personalized latent-state
  modeling is infeasible. It establishes that the current discretization method is
  not robust enough to support that claim.

The implementation is offline, provenance-aware, resumable at recording boundaries,
and designed to keep large data and generated artifacts outside the source tree.

> [!IMPORTANT]
> This repository is exploratory research software, not a medical device. It must not
> be used for diagnosis, patient monitoring, treatment decisions, or unsupervised
> clinical review. Discovered clusters or transitions must not be interpreted as
> neurological states without independent stability, confound, and physiological
> validation.

## Research program

The project separates three questions that are easy to conflate:

### 1. Does the representation contain meaningful EEG structure?

This asks whether nearby latent vectors correspond to intervals with shared
physiological content rather than only recording artifacts, amplitude, subject
identity, or acquisition conditions.

The CHB-MIT retrieval experiment provides a bounded positive answer: known
seizure-related activity is recoverable across subjects above matched random
baselines.

### 2. Can continuous EEG be divided into stable, recurring states?

This is the central unresolved question. A useful state should do more than form a
visually appealing cluster. It should:

- recur in independent parts of a recording;
- reproduce across split halves or separate sessions;
- have nontrivial dwell-time and transition structure;
- remain after controlling for artifacts, amplitude, time, and montage;
- support coherent query-by-example retrieval; and
- admit some physiological or behavioral interpretation without requiring that
  interpretation during fitting.

The current PELT/HDBSCAN pipeline does not meet this standard.

### 3. Can a person navigate the space usefully?

Retrieval need not wait for perfect clustering. A user can query a continuous latent
trajectory directly, inspect nearest intervals, compare repeated patterns, and use
clusters only as optional summaries. This is currently the strongest product path
because exact vector retrieval is the component with confirmatory evidence.

## Current evidence: CHB-MIT validation study

The seizure experiment should be read as the first labeled probe of a broader
latent-navigation system:

> If the representation cannot recover a salient, independently annotated EEG
> phenomenon, there is little reason to trust unlabeled states discovered within it.

Passing that probe is necessary evidence for the broader idea, but it is not
sufficient evidence that the discovered states are meaningful.

### Locked confirmatory cohort

The confirmatory evaluation used seven CHB-MIT subjects that were not used for
development:

`chb04`, `chb06`, `chb07`, `chb11`, `chb12`, `chb13`, and `chb22`

The cohort contained 47 recordings and 75 annotated seizures. Subject selection,
the primary representation, evaluation metrics, baselines, thresholds, and
statistical tests were frozen before confirmatory processing. No parameter was
changed after inspecting the confirmatory results.

### Primary result

The prespecified primary system used overlapping 10-second windows, temporal-pyramid
pooling of frozen LuMamba latents, a development-fit StandardScaler and 128-dimensional
PCA, L2 normalization, and exact inner-product retrieval.

| Evaluation | Vector | Random | Subject-level lift |
|---|---:|---:|---:|
| 10 s graded nDCG@20 — **primary** | 0.1052 | 0.0112 | +0.1116, 95% CI [0.0651, 0.1551] |
| 10 s any-overlap AP@20 | 0.0457 | 0.0025 | +0.0477, 95% CI [0.0252, 0.0715] |
| 30 s graded nDCG@20 — sensitivity | 0.1442 | 0.0111 | +0.1686, 95% CI [0.0988, 0.2361] |
| 30 s any-overlap AP@20 — sensitivity | 0.0736 | 0.0032 | +0.0944, 95% CI [0.0533, 0.1344] |

The subject-bootstrap estimand weights subjects equally, so its lift is not the
simple difference between the two event-macro columns. Confidence intervals use
20,000 subject-level bootstrap resamples.

All seven confirmatory subjects had positive primary graded lift. The 10-second
system passed every frozen gate:

- bootstrap lower bound greater than zero;
- positive lift in at least five of seven subjects;
- positive median subject lift;
- any-overlap AP@20 lift of at least 0.015; and
- vector retrieval passing independently of the secondary reranker.

The 30-second result was stronger but remains a sensitivity analysis. It does not
replace the frozen 10-second primary.

### Oracle control result

An oracle analysis tested whether annotated seizure intervals were distinguishable
from equal-duration interictal controls while preserving cross-subject retrieval.
The primary control domain sampled distant interictal intervals from the same
recording, excluded a 300-second guard around every seizure, used three controls per
seizure, and repeated control selection with four fixed seeds.

Mean subject-macro AP@20 lift across seeds was **+0.1513**, with individual-seed
estimates from **+0.1287 to +0.1784**. Every seed passed the complete confirmatory
gate. The clean-recording and other-seizure-recording control domains were reported
separately and also passed.

One 752-second seizure was ineligible for the oracle query set because no other
subject had a relevant seizure within the frozen 0.25–4.0 duration-ratio gallery.
That event was enumerated rather than silently changing the filter; 74 of 75 oracle
queries were scored.

### What the scores mean for the broader project

The result is statistically convincing but practically limited.

- The primary nDCG@20 is roughly nine times its random baseline.
- The primary AP@20 is roughly eighteen times its random baseline.
- Nevertheless, nDCG@20 of 0.105 and AP@20 of 0.046 remain far from an ideal ranking.

In a qualitative search interface, seizure-related neighbors appear more often than
chance, but many highly ranked windows are still background or weakly related. The
correct framing is therefore:

> Frozen LuMamba embeddings contain reproducible cross-subject seizure information
> that supports above-chance query-by-example retrieval. This is evidence that the
> latent trajectory is not arbitrary, but it does not validate its current discrete
> state labels.

Scaling to more subjects would primarily tighten the generalization estimate. It
should not be assumed to improve retrieval quality because the LuMamba encoder is
frozen and a larger gallery also adds distractors.

## What this study supports—and what it does not

### Supported

- The foundation-model trajectory contains at least one independently verifiable
  physiological signal rather than only opaque variation.
- Cross-subject seizure signal is present in frozen LuMamba representations.
- Fixed 10-second windows produce a reproducible confirmatory effect.
- Exact vector retrieval is sufficient to pass the locked primary gate.
- The effect is not driven by a single confirmatory subject.
- Equal-duration oracle controls remain separable across several nuisance domains.
- CUDA extraction preserves retrieval geometry relative to CPU execution.

### Not supported

The initial system attempted to discover variable-length episodes using PELT with
an RBF cost, cluster those episodes with HDBSCAN, and construct a latent-state
transition graph. Development audits showed that this episode definition was not
credible:

- boundary F1@10 s: approximately 0.072;
- false boundaries per hour: approximately 26.6;
- median seizure-query episode purity: 0.257;
- only 24.1% of seizure-query episodes reached 50% purity;
- 55.2% of seizures were split across multiple episodes; and
- neither seizure edge was captured within 10 seconds for 58.6% of events.

Alternative L2 and conservative RBF segmentation variants did not materially repair
the problem. A supervised eventness upper-bound experiment was also weak. These
results retired PELT episodes, clustering, and transition graphs from the
confirmatory primary.

This is a failure of the current **state-extraction method**, not proof that the
continuous latent trajectory contains no useful state structure. Seizure onset and
offset are also an imperfect definition of a latent-state boundary: one seizure may
contain several internal regimes, and preictal, ictal, and postictal dynamics may
change gradually. The audit therefore rejects the claim that the current nodes are
validated EEG states; it does not reject the broader personalized-navigation
hypothesis.

Soft-DTW reranking was retained as a prespecified secondary analysis but did not
improve confirmatory vector retrieval. Its 10-second subject-level increment was
-0.0230 with a confidence interval spanning zero. It cannot rescue or replace the
vector primary.

The repository retains these branches because scientifically useful prototypes
should preserve their failure analysis, not just their successful endpoint. The
current Streamlit demo intentionally omits the old two-state transition view.

## Study design

### Development and confirmation

| Stage | Subjects | Purpose |
|---|---|---|
| Development train | `chb01`, `chb02`, `chb03` | Fit reducers and develop representations |
| Development validation | `chb15`, `chb16` | Compare bounded alternatives |
| Development test | `chb19`, `chb20` | Development-scale gate |
| Locked confirmation | `chb04`, `chb06`, `chb07`, `chb11`, `chb12`, `chb13`, `chb22` | Once-only confirmatory evaluation |

The confirmatory cohort was frozen in
[`configs/data/chbmit_confirmatory_frozen.yaml`](configs/data/chbmit_confirmatory_frozen.yaml).
The complete decision contract is in
[`configs/evaluation/chbmit_confirmatory_locked.yaml`](configs/evaluation/chbmit_confirmatory_locked.yaml).

### Query and gallery contract

- Evaluation unit: one annotated seizure.
- Query mapping: fixed-grid window with maximum ictal overlap; earliest window breaks
  ties.
- Gallery: all fixed-grid windows from the confirmatory recordings.
- Exclusion: every window from the query subject.
- Primary relevance: fraction of a window covered by the union of seizure annotations.
- Compatibility relevance: any seizure overlap.
- Primary metric: graded nDCG@20.
- Compatibility metric: AP@20.
- Primary retrieval: exact inner product over L2-normalized vectors.
- Secondary retrieval: soft-DTW reranking of the top 100 vector candidates.

Annotations select evaluation queries and calculate relevance. They are not used to
train or fine-tune LuMamba.

## System model and evidence boundary

```mermaid
flowchart LR
    A["Hours of personal EEG"] --> B["Montage normalization<br/>filtering + quality control"]
    B --> C["5 s windows<br/>1.25 s stride"]
    C --> D["Frozen LuMamba<br/>32 × 384 patch latents"]
    D --> E["Continuous latent trajectory"]
    E --> F["Fixed-window pooling"]
    F --> G["Query-by-example retrieval<br/>confirmatory evidence"]
    E -.-> H["Stable-state model<br/>not yet validated"]
    H -.-> I["Recurring states + dwell times"]
    I -.-> J["Transition graph"]
```

LuMamba is used as a frozen representation model. NeuroState Navigator does not
modify or redistribute its weights. Solid arrows mark the path exercised by the
current confirmatory retrieval study. Dashed arrows mark the central state-discovery
work that remains unresolved.

The current CHB-MIT implementation pools overlapping 10-second windows with a
1 + 2 + 4 temporal pyramid, applies a development-only StandardScaler and
128-dimensional PCA, L2-normalizes the vectors, and performs exact inner-product
retrieval. Those choices define the validated case study; they are not assumed to be
the final state model for personal longitudinal EEG.

### Preprocessing

- Target sampling rate: 256 Hz
- Bandpass: 0.1–75 Hz
- Notch: 60 Hz
- Model window: 1,280 samples / 5 seconds
- Model stride: 320 samples / 1.25 seconds
- Patch width: 40 samples
- Output: 32 temporally aligned latent patches per model window
- Storage: Zarr trajectories with timestamps, overlap weights, quality scores, and
  reduced latents

Overlapping model outputs are stitched onto a global patch timeline. Fixed-window
retrieval pools from the unreduced frozen latents; dimensionality reduction is fit
using development-training subjects only.

## Interactive demo

The current Streamlit application is a view of the validated CHB-MIT retrieval case
study, not the complete long-term product and not the retired one-subject clustering
prototype.

```powershell
uv run neurostate serve --mode ui --port 8501
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501).

The application provides:

1. **Confirmatory results** — absolute vector and random scores, confidence
   intervals, subject-level lift, and CUDA parity.
2. **Fixed-window retrieval** — exact search over 63,359 confirmatory 10-second
   windows, with same-subject exclusion and EEG previews.
3. **EEG browser** — bounded, decimated viewing across 47 confirmatory recordings.
4. **Scope and limitations** — explicit separation of validated, secondary, and
   retired claims.

Build the compact demo gallery after producing the confirmatory report:

```powershell
uv run python scripts/build_confirmatory_demo_index.py
```

Generated demo artifacts are stored beneath
`D:\NeuroNavigator\artifacts\ui\chbmit_confirmatory\10s`.

## Installation

### Requirements

- Windows or Linux
- Python 3.11
- [uv](https://docs.astral.sh/uv/)
- Git with submodule support
- Sufficient storage for CHB-MIT data and derived trajectories
- An NVIDIA CUDA GPU is strongly recommended for full extraction

Clone and initialize the environment:

```powershell
git clone <repository-url>
cd NeuroNavigator
git submodule update --init --recursive
uv sync --extra dev
```

Large files default to `D:\NeuroNavigator`. To use another volume:

```powershell
$env:NEUROSTATE_STORAGE_ROOT = "D:\NeuroNavigator"
```

Download the separately licensed LuMamba checkpoint:

```powershell
$env:HF_TOKEN = "<your-hugging-face-token>"
uv run python scripts/download_weights.py --all
uv run neurostate verify-model
```

The expected checkpoint location is:

```text
D:\NeuroNavigator\artifacts\checkpoints\lumamba\
```

The checkpoint SHA-256 used for this study is:

```text
352451401ca7dd31dbdef853be2aff993fdb68d4e365fe116a9512ad0fd04c44
```

BioFoundation is pinned as a Git submodule. The confirmatory run used commit:

```text
68bd7cc1f07239159d7b2406fdc5ad01423a45c0
```

### CUDA

The validated confirmatory environment used:

- PyTorch 2.7.1+cu128
- CUDA 12.8 runtime
- NVIDIA GeForce RTX 5050 Laptop GPU

Before scaling extraction, run the bounded CPU/CUDA parity gate:

```powershell
python scripts/verify_cuda_parity.py
```

The locked pooled retrieval-vector cosine threshold is 0.999. The confirmatory
environment achieved 0.999945 and repeated CUDA inference was bitwise deterministic.
Raw CPU and CUDA latent tensors are not required to be elementwise identical; the
gate is defined at the normalized retrieval-vector level used downstream.

## Reproducing the study

The commands below assume `NEUROSTATE_STORAGE_ROOT` points to a large-data volume.
Stages write completion markers and refuse unsafe reuse when inputs or
configurations change.

### 1. Development cohort

```powershell
uv run neurostate download-data `
  --dataset chbmit_gate `
  --config configs/data/chbmit_gate.yaml

uv run neurostate build-manifest `
  --dataset chbmit_gate `
  --config configs/data/chbmit_gate.yaml

uv run neurostate preprocess `
  --dataset chbmit_gate `
  --config configs/data/chbmit_gate.yaml

uv run neurostate extract `
  --dataset chbmit_gate `
  --config configs/data/chbmit_gate.yaml `
  --device cuda

uv run neurostate fit-reducer `
  --dataset chbmit_gate `
  --config configs/data/chbmit_gate.yaml `
  --dimensions 64

uv run neurostate transform-trajectories `
  --dataset chbmit_gate `
  --dimensions 64
```

The development analyses are deliberately separate scripts so each scientific
decision leaves an independent report:

```powershell
uv run python scripts/evaluate_fixed_multiscale_windows.py
uv run python scripts/evaluate_fixed_window_end_to_end.py
uv run python scripts/evaluate_eventness_upper_bound.py
uv run python scripts/evaluate_segmentation_candidates.py
uv run python scripts/evaluate_oracle_control_hierarchy.py
```

### 2. Confirmatory cohort

Do not alter the locked configuration after inspecting confirmatory outcomes.

```powershell
uv run neurostate download-data `
  --dataset chbmit_confirmatory `
  --config configs/data/chbmit_confirmatory.yaml

uv run neurostate build-manifest `
  --dataset chbmit_confirmatory `
  --config configs/data/chbmit_confirmatory.yaml

uv run neurostate preprocess `
  --dataset chbmit_confirmatory `
  --config configs/data/chbmit_confirmatory.yaml

python scripts/extract_confirmatory_cuda.py --batch-size 32
```

The confirmatory trajectories must receive the already fitted development reducer
before the oracle and secondary soft-DTW analyses. Apply that exact reducer without
fitting anything on confirmatory data:

```powershell
uv run python -c "from pathlib import Path; from neurostate.embeddings.reduction import transform_trajectories; from neurostate.paths import ARTIFACT_ROOT; root=ARTIFACT_ROOT/'embeddings'; reducer=root/'reducers'/'chbmit_gate'/'pca_64'; transform_trajectories(root/'chbmit_confirmatory', reducer/'standard_scaler.joblib', reducer/'pca.joblib')"
```

The once-only evaluation entry points are:

```powershell
python scripts/evaluate_confirmatory_fixed_windows.py
python scripts/evaluate_confirmatory_oracle.py
python scripts/build_confirmatory_decision.py
python scripts/build_confirmatory_demo_index.py
```

The oracle, consolidated-decision, and demo-index entry points refuse to overwrite
their canonical artifacts. The fixed-window evaluation is governed procedurally as
a once-only run and should not be invoked again after inspecting its result. Preserve
the original artifacts rather than rerunning after seeing outcomes.

## Artifact contract

Raw data and generated artifacts are never expected inside the Git worktree.

```text
D:\NeuroNavigator\
├── data\
│   └── raw\chbmit\1.0.0\
└── artifacts\
    ├── checkpoints\lumamba\
    ├── manifests\
    ├── processed\
    ├── embeddings\
    ├── reports\
    │   ├── cuda_parity\
    │   ├── confirmatory_fixed_windows\
    │   ├── confirmatory_oracle\
    │   └── confirmatory_decision\
    └── ui\chbmit_confirmatory\10s\
```

The canonical consolidated result is:

```text
D:\NeuroNavigator\artifacts\reports\confirmatory_decision\decision.json
```

It records the cohort, decision status, primary and sensitivity results, CUDA parity,
oracle eligibility, interpretation boundary, source paths, file sizes, and SHA-256
hashes for the frozen inputs and canonical reports.

## Repository layout

```text
configs/
  data/                  Dataset selections, preprocessing, and subject splits
  evaluation/            Development strategy and locked confirmatory contracts
scripts/                 Reproducible analyses, CUDA checks, and report builders
src/neurostate/
  clustering/            Retained exploratory clustering and transition code
  data/                  Download, manifest, montage, and preprocessing stages
  embeddings/            LuMamba extraction, stitching, pooling, and reduction
  evaluation/            Retrieval metrics, controls, statistics, and audits
  models/                Frozen LuMamba adapter and checkpoint validation
  retrieval/             Exact vector search and secondary soft-DTW
  segmentation/          PELT implementations retained for failure analysis
  ui/                    Confirmatory Streamlit application and bounded data loaders
tests/                    Unit and integration contracts
neuronavigatorspec.md     Original milestone-level research specification
```

## Validation

Run the complete local quality gate:

```powershell
uv run ruff check src scripts tests
uv run mypy src scripts
uv run pytest
```

At the time of this README revision:

- 85 tests passed in the source-only environment;
- six checkpoint integration tests were skipped because licensed weights are not
  distributed with the repository;
- one CUDA-only test was skipped in the CPU test environment;
- with the separately downloaded checkpoint available, the six integration tests
  also passed (91 passed, one CUDA-only skip);
- Ruff passed; and
- strict mypy passed across 86 Python files.

Checkpoint integration tests require the separately downloaded LuMamba weights.
Full data, CUDA, and scientific reproduction require the external artifacts described
above; a passing unit suite alone is not evidence that those stages were rerun.

## Limitations

1. **Latent-state discovery remains unvalidated.** The project can produce a
   continuous trajectory and retrieve from it, but it cannot yet claim that its
   discrete nodes represent stable physiological states.
2. **Confounds have not been ruled out for personalized states.** Artifact,
   amplitude, impedance, session time, vigilance, and acquisition drift may dominate
   unsupervised structure unless explicitly audited.
3. **Small confirmatory cohort.** Seven held-out subjects establish a reproducible
   signal but not broad population generalization.
4. **Pediatric, clinical dataset.** CHB-MIT is not representative of all ages,
   seizure types, montages, devices, or acquisition environments.
5. **Annotation-assisted evaluation.** Annotations select evaluation queries and
   define relevance. The system is retrieval-by-example, not prospective seizure
   detection.
6. **Modest absolute ranking quality.** Passing a prespecified gate does not imply
   strong end-user performance.
7. **Frozen encoder.** LuMamba was not fine-tuned for seizure similarity. Larger
   galleries do not guarantee better rankings.
8. **Single-dataset confirmation.** Siena remains reserved as an external dataset;
   no external-dataset confirmatory claim is made here.
9. **No clinical validation.** There was no reader study, workflow evaluation,
   calibration study, or safety analysis.

The most informative next research experiment would be a single, prespecified
personalized longitudinal feasibility study rather than additional seizure
hyperparameter sweeps. Several hours from one or a few subjects should contain known
recurring conditions—such as eyes-open/eyes-closed periods, sleep stages, repeated
tasks, or separate sessions—while leaving the state model unsupervised.

A credible state-discovery result should pass predefined tests for split-half
reproducibility, recurrence across sessions, dwell-time and transition stability,
query coherence, and resistance to artifact and recording-time confounds. A temporal
model such as an HMM or hidden semi-Markov model is a more direct candidate than
independent PELT segmentation followed by clustering. If discovered states fail
those tests, the broader latent-navigation concept should remain a visualization
prototype rather than a scientific claim.

## Data and model provenance

- **CHB-MIT Scalp EEG Database v1.0.0** — John Guttag, PhysioNet, 2010,
  [doi:10.13026/C2K01R](https://doi.org/10.13026/C2K01R).
- **LuMamba** — Danaé Broustail, Anna Tegon, Thorir Mar Ingolfsson, Yawei Li, and
  Luca Benini, *Latent Unified Mamba for Electrode Topology-Invariant and Efficient
  EEG Modeling*, [arXiv:2603.19100](https://arxiv.org/abs/2603.19100).
- **BioFoundation code** —
  [github.com/pulp-bio/BioFoundation](https://github.com/pulp-bio/BioFoundation).

CHB-MIT data remains subject to PhysioNet's access and citation requirements.
LuMamba weights are downloaded separately and remain subject to the publisher's
license and responsible-use terms. This repository does not redistribute either
dataset or model weights.

## License

NeuroState Navigator source code is released under the [MIT License](LICENSE).
Third-party datasets, submodules, and model weights retain their own licenses and
terms.
