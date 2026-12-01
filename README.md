# Lightweight Real-Time Edge Fall Detection via Selective State Space Models (Mamba)

A reproducible, software-only research prototype for classifying prerecorded inertial-sensor windows as `fall` or `non_fall`. It compares a lightweight CNN-LSTM baseline with a CPU-compatible **Mamba-inspired** gated state-space model. The latter is a transparent PyTorch recurrence, **not the official Mamba architecture**.

> **Research prototype disclaimer:** this is not a medical device, is not clinically validated, and has not been tested on live wearable or embedded hardware. CPU timings are measured on the computer running the scripts. SisFall includes simulated falls; whole-trial labels do not provide fall onset/offset annotations.

## 1. Requirements (Apple Silicon / macOS)

Python 3.10–3.13 is supported by the project metadata. Use Python 3.11 or 3.12 if already installed. No CUDA, physical sensor, or live connection is required.

```bash
cd MambaFallDetection
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
```

If you do not want editable installation, `python -m pip install -r requirements.txt` is also supported; commands below assume you run them from the repository root. On an M1 Mac, pip should install the compatible PyTorch wheel. Core inference runs on CPU.

## 2. Get the real SisFall dataset

1. Read `docs/dataset_card.md` and the SisFall paper.
2. Download the dataset archive from the official project's supplementary materials if available. The original project download URL has been reported broken in public repositories, so availability must be checked at download time. The paper is available at https://pmc.ncbi.nlm.nih.gov/articles/PMC5298771/.
3. Extract the archive so text recordings such as `D01_SA01_R01.txt` and `F01_SA01_R01.txt` are under `data/raw/SisFall/`. Nested participant folders are supported.
4. Inspect before preparing:

```bash
python -m scripts.inspect_dataset --data-root data/raw/SisFall
```

The dataset is not bundled. This repository's current execution environment did not contain the real SisFall files, so no SisFall metrics are included or claimed.

## 3. Prepare windows

Review `configs/data.yaml` before running. The initial configuration uses 200 Hz, 2-second windows (400 samples), 50% overlap, raw columns `[0,1,2,6,7,8]`, and explicit scale factors. SisFall contains two accelerometers and one gyroscope; this configuration selects ADXL345 xyz plus ITG3200 xyz. Verify the archive's included readme, raw row structure, sensor mapping, and scales before treating it as scientifically validated. The parser rejects unexpected column counts rather than guessing.

```bash
python -m scripts.prepare_dataset --config configs/data.yaml
```

Outputs include `data/processed/X_{train,val,test}.npy`, labels, `metadata.json`, `windows_metadata.jsonl`, `split_manifest.json`, and `models/preprocessing/scaler.json`. Splits are participant-wise and asserted disjoint. Scaler statistics are fit only on training-participant windows. `Dxx` trials are treated as non-fall ADL and `Fxx` trials as fall; `D`/`F` trial-level labels are weak labels across all windows in that recording. This does not identify fall onset or offset. If the recording naming or labeling differs from this convention, stop and adapt the dataset adapter instead of using these assumptions.

## 4. Train the two models

```bash
python -m scripts.train_model --config configs/cnn_lstm.yaml
python -m scripts.train_model --config configs/mamba_inspired.yaml
```

For a quick pipeline check (at most two epochs per model), use `--smoke-test`. Smoke-test results are not research evidence:

```bash
python -m scripts.train_model --config configs/cnn_lstm.yaml --smoke-test
python -m scripts.train_model --config configs/mamba_inspired.yaml --smoke-test
```

Training saves best validation-loss checkpoints and training histories in `models/checkpoints/` and `results/logs/`. Both models use the same processed windows and subject split. Training requires both classes in train and validation splits; it exits with a useful error otherwise. The test split is not used for checkpoint selection.

## 5. Evaluate and benchmark

After both models have trained:

```bash
python -m scripts.evaluate --config configs/evaluation.yaml
```

This evaluates the untouched test participants and writes JSON metrics, `results/metrics/model_comparison.csv`, confusion-matrix plots, training curves, and a model-comparison plot. It reports per-class precision/recall/F1, macro/weighted F1, fall sensitivity, false-positive rate, and ROC/PR metrics when defined. Latency uses `time.perf_counter_ns`, warm-up, and repeated single-window CPU inference. Compare median/p95 latency with the configured 2-second input window; a fast benchmark alone does not prove end-to-end real-time performance.

For one model:

```bash
python -m scripts.benchmark --model cnn_lstm --warmup 20 --repeats 200
python -m scripts.benchmark --model mamba_inspired --warmup 20 --repeats 200
```

Results are machine- and environment-specific. The project does not pre-populate experimental metrics or plots.

## 6. Run the local dashboard

Train at least one model first, then:

```bash
python -m streamlit run app/dashboard.py
```

Upload a CSV containing these canonical columns: `acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z`. The current training configuration expects acceleration in **g**, gyroscope in **degrees/second**, and 200 Hz sampling. Include at least 400 samples for a 2-second window. The app checks channels, units, rate, and numeric integrity, plots signals, and reports predicted class, class probabilities, and latency. It uses the saved training scaler and checkpoint. It does not train at startup. Uploads in m/s², radians/s, or raw counts must be converted correctly before inference; simply selecting the expected unit is not a conversion.

## 7. Tests and synthetic software smoke tests

```bash
pytest -q
```

Tests create a small **synthetic SisFall-shaped fixture in a temporary directory**. They check parsing, window boundaries, subject-disjoint splitting, train-only scaler provenance, model forward/backward, state-dict save/load, and CSV validation. This is software verification only, not dataset evidence. To run a full synthetic end-to-end smoke training, use the temporary fixture generated by the tests or create a separate fixture dataset; never merge it into SisFall results.

## 8. Optional ONNX

Only attempt after the PyTorch core works:

```bash
python -m pip install -e ".[onnx]"
python -m scripts.export_onnx --model cnn_lstm
```

The export script is optional. Export success alone is not evidence of numerical equivalence or faster inference; validate both before claiming an optimization.

## Repository map

- `src/falldet/`: data adapter, preprocessing, models, training, evaluation, inference.
- `scripts/`: inspector, preparation, training, evaluation, benchmark, optional ONNX export.
- `configs/`: versioned YAML settings.
- `app/dashboard.py`: local Streamlit dashboard.
- `tests/`: synthetic-fixture software tests.
- `docs/`: dataset provenance, methods, architecture, limitations, results status, final review.
- `data/raw/`, `data/processed/`, checkpoints and results: generated/user-supplied data; excluded from Git by default.

## Reproducibility and limitations

The default seed is 42. Training is deterministic where supported by the installed PyTorch operators; hardware/library differences can still affect exact outcomes. Windows overlap, so window scores from the same recording are correlated. Report subject-wise test performance and avoid interpreting window-level metrics as independent event-level outcomes. See `docs/` before presenting this work.
