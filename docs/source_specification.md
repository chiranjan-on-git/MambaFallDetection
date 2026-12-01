# Project Build Specification

## Lightweight Real-Time Edge Fall Detection via Selective State Space Models (Mamba)

**Purpose:** Give this specification to an AI coding agent or developer
to build the project end to end.\
**Environment:** Apple Silicon Mac (M1), macOS, software-only; no
physical wearable or live sensor.\
**Integrity rule:** Use real, attributed public dataset recordings for
the main experiments. Never fabricate metrics, claim synthetic data is
real, or claim live wearable hardware was tested.

## 1. Project overview

Build a reproducible machine-learning research prototype that detects
falls from prerecorded wearable inertial measurement unit (IMU) sensor
data. Compare a CNN-LSTM baseline with a Mamba-inspired selective
state-space sequence model, then demonstrate inference through a local
software dashboard.

The project consumes recorded sensor sequences or supported CSV files,
prepares fixed-length windows, predicts `fall` or `non_fall`, and
displays predictions and evaluation results. "Real-time edge" is
evaluated through measured inference latency and model footprint on the
available computer. Because no wearable or embedded edge board is
available, describe these as software-side measurements on the Mac, not
wearable hardware validation.

**Research question:** Can a lightweight Mamba-inspired sequence model
offer a useful accuracy/efficiency trade-off compared with a CNN-LSTM
baseline for fall detection from recorded IMU data?

**Models:** (A) CNN-LSTM baseline; (B) Mamba-inspired selective
state-space model. Use an official Mamba implementation only if
compatible, installable, and tested. Otherwise implement a clearly named
`MambaInspiredClassifier` in ordinary PyTorch and do not call it the
official Mamba architecture.

## 2. Scope and non-goals

### In scope

-   Dataset acquisition instructions and provenance documentation.
-   Dataset inspection, parsing, validation, preprocessing, and window
    generation.
-   Leakage-resistant subject-wise train/validation/test splits.
-   CNN-LSTM and Mamba-inspired models.
-   Reproducible training, checkpoints, logs, and configuration.
-   Evaluation metrics, confusion matrices, plots, and efficiency
    benchmarks.
-   Local Streamlit dashboard for prerecorded data.
-   Optional ONNX export/quantization, only if validated.
-   Tests, setup instructions, dataset card, methodology, architecture,
    limitations, and final-review notes.

### Out of scope

-   Physical sensor collection, Bluetooth, smartwatch, or live wearable
    integration.
-   Clinical readiness, safety certification, or claims of universal
    fall-detection performance.
-   Treating synthetic-data results as real experimental results.
-   Hard-coded favorable predictions or fake metrics.
-   Claiming embedded-device performance when only a Mac was tested.

## 3. Dataset

Use the public **SisFall** fall-detection dataset as the recommended
primary dataset, subject to verifying current availability, source, and
usage/license terms. Record the exact source URL, download date,
archive/version, and applicable terms in `docs/dataset_card.md`. Do not
commit the full dataset to Git unless redistribution is explicitly
permitted.

Before writing the parser, inspect real files and establish: - filename
conventions and participant IDs; - column count and order; - which
channels correspond to the intended three-axis accelerometer and
three-axis gyroscope; - units, scale factors, and sampling rates; -
ADL/fall trial identifiers and label meaning; - whether labels apply to
whole trials or intervals; - missing values, malformed rows, saturation,
and file inconsistencies.

Do **not** blindly select the first six columns. Create
`scripts/inspect_dataset.py` to report the actual structure and
metadata. If channel mapping cannot be verified, fail with a useful
message rather than guessing.

Define the binary task as classifying fixed-length windows into `fall`
or `non_fall`. Only apply a trial label to all windows if that
interpretation is valid for the chosen dataset and is clearly
documented. Do not invent fall onset/offset annotations. Explain
ambiguities and label limitations.

Do not mix datasets by default. A secondary dataset requires its own
adapter, channel mapping, label policy, and evaluation protocol.

## 4. Preprocessing and data integrity

Implement a deterministic configurable pipeline: 1. Load raw recordings
through a dataset-specific adapter. 2. Validate channels, sample rate,
units, labels, and sample integrity. 3. Convert to a canonical channel
order: `acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z`. 4. Convert units
when required and document conversions. 5. Log malformed/skipped files
with reasons. 6. Segment each recording into fixed-length windows; start
with 2 seconds only if consistent with verified sampling rate and
project requirements. 7. Use configurable overlap (initially 50% if
appropriate). 8. Assign labels using the documented label policy. 9.
Save windows, metadata, and split manifest. Never create windows across
recording boundaries.

**Leakage prevention is mandatory:** - Split participants before fitting
normalization or other learned preprocessing. - Keep every recording
from one participant in only one split. - Fit scaler statistics on
training data only, then apply the same saved scaler to validation,
test, and inference data. - Save subject IDs in
`data/processed/split_manifest.json`. - Assert programmatically that
train/validation/test subjects do not overlap. - Training scripts must
use the same saved split manifest, not independently recreate splits. -
Never use test data for hyperparameter tuning, threshold selection, or
checkpoint selection. - Use deterministic seeds and document them.

Suggested artifacts: - `data/processed/X_train.npy`, `y_train.npy`; -
`data/processed/X_val.npy`, `y_val.npy`; - `data/processed/X_test.npy`,
`y_test.npy`; - `data/processed/metadata.json`; -
`data/processed/split_manifest.json`; -
`models/preprocessing/scaler.json` or equivalent portable artifact.

Use sequence tensor shape `(number_of_windows, time_steps, channels)`
and document every shape. Do not commit large raw or processed datasets
by default. Include a small synthetic fixture only for software smoke
tests, clearly marked as synthetic.

## 5. Model A: CNN-LSTM

Implement a PyTorch classifier that accepts
`(batch, time_steps, channels)`, uses temporal convolution layers for
local feature extraction, activation/normalization, optional dropout,
one or more LSTM layers for temporal dependencies, and a two-class
logits head. Keep it lightweight, expose hyperparameters in config
files, and record total/trainable parameter counts.

## 6. Model B: Mamba-inspired state-space model

Implement a PyTorch sequence classifier with input projection,
documented state-space/sequence-mixing block and selection/gating
mechanism, residual connections/normalization as appropriate, and a
classification pooling/head. Expose model width, state size, and block
count.

Use CPU-compatible operators. CPU inference must work. Apple MPS may be
an optional acceleration path but must not be required. Test forward
pass, output shape, finite logits/loss, backward gradients, save/load
consistency, and CPU inference. Document the exact implementation; do
not claim equivalence to the official Mamba architecture unless it is
actually implemented and verified.

Both models must use the same dataset version, windows, label policy,
subject-wise splits, evaluation code, and comparable training budget.
Document any differences.

## 7. Training

Provide a common training framework and separate commands/configurations
for each model. Support: - deterministic seed; - configurable epochs,
batch size, learning rate, weight decay, patience, and model
parameters; - training-only normalization; - class weighting or another
justified class-imbalance strategy; - validation-based checkpoint
selection and early stopping; - best checkpoint plus config saved; -
per-epoch training/validation loss and metrics; - logs and environment
metadata; - graceful errors if a split lacks a class.

Provide a tiny smoke-test mode for quick pipeline validation, distinct
from full experiments. All README commands must match actual implemented
commands.

Possible command design (adapt to the implementation and test every
command):

``` bash
python -m scripts.inspect_dataset --data-root data/raw/SisFall
python -m scripts.prepare_dataset --config configs/data.yaml
python -m scripts.train_model --config configs/cnn_lstm.yaml
python -m scripts.train_model --config configs/mamba_inspired.yaml
python -m scripts.evaluate --config configs/evaluation.yaml
```

## 8. Evaluation

Evaluate both models on the same untouched test participants.

### Classification metrics

Report accuracy; precision, recall, and F1 for each class; macro and
weighted F1; confusion matrix with labels/counts; classification report;
fall sensitivity/recall; and false-positive rate or false alarms per
window if clearly defined. ROC-AUC and PR-AUC may be reported only when
appropriate.

Discuss missed falls and false alarms, not just accuracy. Overlapping
windows from the same recording are correlated; do not imply
window-level scores are independent subject-level or event-level
performance.

### Efficiency

Measure: - total and trainable parameter count; - saved checkpoint size
in MB; - median and percentile CPU inference latency per window after
warm-up; - batch size, warm-up count, and timing repetitions; -
CPU/Mac/Python/PyTorch environment; - optional memory if measured
reliably; - optional ONNX size and latency if export succeeds.

Use a monotonic high-resolution timer and the same benchmark conditions
for both models. Do not call the model "real-time" based on one timing.
Compare measured latency with the duration represented by a window and
explain the benchmark conditions.

Save results: - `results/metrics/model_comparison.csv`; -
`results/metrics/cnn_lstm_metrics.json`; -
`results/metrics/mamba_inspired_metrics.json`; -
`results/plots/confusion_matrix_cnn_lstm.png`; -
`results/plots/confusion_matrix_mamba_inspired.png`; -
`results/plots/training_curves.png`; -
`results/plots/model_comparison.png`; - `results/logs/`.

Every metric and plot must be generated from actual predictions and run
outputs, not hand-entered values.

## 9. Local dashboard

Build a local Streamlit app, run on the user's computer.

Required features: 1. Show project title, purpose, and
research-prototype disclaimer. 2. Select a provided recording/window or
upload a supported CSV. 3. Validate columns, units, sampling rate, and
sufficient sequence length; show helpful errors. 4. Plot accelerometer
and gyroscope time series. 5. Select CNN-LSTM, Mamba-inspired model, or
both. 6. Run inference using saved checkpoints and the exact training
preprocessing artifact. 7. Display predicted class, class probabilities,
and inference latency. 8. Compare both model predictions and latencies.
9. Display actual evaluation metrics and confusion matrices generated by
scripts. 10. If checkpoints are missing, show setup instructions; do not
silently train at app startup. 11. Never hard-code predictions or
fabricate metrics.

Document a canonical CSV schema with sample index/timestamp and six
named channels, e.g. `acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z`, plus
expected units, sampling rate, and minimum duration. Do not assume
uploaded units match training units without validation. Any synthetic
demo input must be explicitly labeled synthetic and must never be used
as evaluation evidence.

## 10. Optional ONNX and quantization

After the core pipeline works: - attempt ONNX export; - compare exported
outputs against PyTorch within a stated tolerance; - benchmark ONNX
Runtime CPU if supported; - try dynamic quantization only for supported
operators/layers; - record failures and limitations honestly; - compare
size, latency, and metrics before/after optimization.

Optional export must not block the core project. Never claim an
optimization without measured evidence.

## 11. Suggested repository layout

``` text
MambaFallDetection/
├── README.md
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── configs/
│   ├── data.yaml
│   ├── cnn_lstm.yaml
│   ├── mamba_inspired.yaml
│   └── evaluation.yaml
├── data/
│   ├── raw/                 # user-downloaded; not committed
│   ├── processed/           # generated; usually not committed
│   └── sample_demo/
├── src/falldet/
│   ├── __init__.py
│   ├── dataset.py
│   ├── sisfall.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── training.py
│   ├── evaluation.py
│   ├── inference.py
│   └── utils.py
├── scripts/
│   ├── inspect_dataset.py
│   ├── prepare_dataset.py
│   ├── train_model.py
│   ├── evaluate.py
│   ├── benchmark.py
│   └── export_onnx.py
├── app/dashboard.py
├── models/
│   ├── checkpoints/         # generated by training
│   └── preprocessing/
├── results/
│   ├── metrics/
│   ├── plots/
│   └── logs/
├── tests/
│   ├── test_data.py
│   ├── test_models.py
│   ├── test_splits.py
│   └── test_inference.py
└── docs/
    ├── dataset_card.md
    ├── methodology.md
    ├── architecture.md
    ├── experiment_results.md
    ├── limitations.md
    └── final_review_notes.md
```

Adjust organization if needed, but all capabilities must be integrated
and documented.

## 12. Acceptance criteria

The project is complete only when the following are satisfied.

### Environment and data

-   Fresh virtual environment installs on Apple Silicon macOS.
-   Documented commands are tested; no CUDA requirement.
-   Dataset paths are configurable; no personal absolute paths.
-   Inspector reports actual files, subjects, classes, channels, and
    sample counts.
-   Parser is tested on real files when available; units and channel
    mapping documented.
-   Preprocessing is deterministic, respects recording boundaries, and
    has explicit labels.
-   Split manifest has no subject overlap.
-   Scaler is fit on training only.
-   Data-label limitations are explained.

### Models and experiments

-   Both models pass forward/backward and save/load tests.
-   Both can complete a small smoke-test training run.
-   Same split and evaluation pipeline are used.
-   Config, training history, checkpoints, and logs are saved.
-   No test-set leakage.
-   Results and plots are code-generated from actual predictions.
-   Benchmark methodology and environment are recorded.

### Dashboard and docs

-   Dashboard launches with documented command.
-   Upload/selection, validation, plots, and inference work when
    checkpoints exist.
-   Missing checkpoints and invalid data produce useful messages.
-   Research-prototype disclaimer is visible.
-   Dataset source/terms, architecture, methodology, results,
    limitations, and reproduction steps are documented.

## 13. Final-review materials

Prepare a report/presentation covering: 1. Problem statement and
motivation. 2. Research question and objectives. 3. Dataset source,
contents, label policy, and usage considerations. 4. End-to-end
architecture. 5. Signal preprocessing and windowing. 6. Subject-wise
split and leakage prevention. 7. CNN-LSTM design. 8. Mamba-inspired
state-space design. 9. Training configuration. 10. Actual results and
confusion matrices. 11. Parameter count, file size, CPU latency, and
optional optimization results. 12. Dashboard demonstration. 13.
Limitations: simulated falls, dataset population, trial/window labels,
no live hardware, no clinical validation. 14. Future work: additional
datasets, event-level evaluation, wearable deployment, prospective
validation.

Do not fill slides with invented metrics. If full training has not run,
mark results pending.

## 14. Instructions to the AI coding agent

Build a coherent runnable repository, not isolated snippets. Inspect the
environment and files first. Implement in the order below and test each
stage: 1. Repository scaffold, configs, environment, README. 2. Dataset
inspector and SisFall parser. 3. Validation, channel conversion,
labeling, windows, subject-wise split, training-only normalization. 4.
Data tests and real-file parser smoke test. 5. CNN-LSTM training. 6.
Mamba-inspired model and training. 7. Evaluation, plots, and benchmarks.
8. Inference API and checkpoint loading. 9. Streamlit dashboard. 10.
Optional ONNX/quantization. 11. Full documentation and acceptance tests.

Use reliable CPU-compatible dependencies for Apple Silicon; do not
require NVIDIA CUDA or physical sensors. Before finishing, run tests, a
tiny end-to-end smoke test, and the dashboard startup test; verify
README commands and leakage safeguards; list files created; and provide
a completion report marking every item `completed`, `not completed`, or
`blocked`, with evidence.

If the real dataset is absent or inaccessible, do not fabricate results.
Complete independent components, give precise acquisition instructions,
and mark real-data training and metrics pending until actually executed.
Do not claim a task was run unless it was run successfully.
