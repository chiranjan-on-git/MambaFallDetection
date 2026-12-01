# Implementation and verification status

Last checked: 2026-10-27. This repository was built in a Linux x86_64 execution environment, not on an Apple Silicon Mac. The real SisFall archive was not present. Do not interpret software smoke metrics as SisFall results.

## Completed with execution evidence

- Repository, configuration, source modules, scripts, dashboard source, documentation and tests created.
- Seven pytest tests passed in the available environment (`PYTHONPATH=src:. pytest -q`; latest result: `7 passed in 3.43s`).
- End-to-end synthetic fixture: 6 synthetic participants, D/F trials, 24 windows of shape `(400, 6)`, subject-disjoint 16/4/4 train/validation/test windows, no skipped files.
- CNN-LSTM and Mamba-inspired smoke training both completed 2 epochs on synthetic fixture data; checkpoints saved and both models evaluated on synthetic test windows. Full report: `results/logs/synthetic_smoke_test.json`.
- CPU benchmark executed with 2 warm-up and 5 timing repetitions per model in this synthetic smoke run. These few-repetition timings are only smoke evidence and must not be reported as final benchmark results.
- Model forward/backward and save/load consistency tested. Dataset parsing, windows, split disjointness, scaler provenance and CSV validation tested.
- Python source compilation passed using `python -m compileall -q src scripts app tests`.

## Blocked / not yet verified

- Real SisFall download, archive/version/license verification, inspection of actual recordings, and parser validation against actual files: blocked because data was absent and network DNS/download access was unavailable.
- Full SisFall training, test metrics, scientific plots and meaningful benchmark comparison: pending real data.
- Native Streamlit dashboard launch: blocked in this environment because Streamlit was not installed and package installation failed due to unavailable network/DNS. The dashboard source can be syntax-checked but its UI runtime was not verified here.
- Native Apple Silicon/M1/macOS install and CPU smoke test: not run; execution environment is Linux x86_64. Editable package installation was not verified because build-isolation tried to download setuptools and the environment had no DNS/network access.
- ONNX export and quantization: optional and not run.

## Synthetic smoke outputs are not scientific results

The smoke fixture uses generated random values shaped like SisFall recordings. Its metrics, class predictions and latency are only evidence that pipeline components connect. They must not be described as real-data performance or included in a SisFall model comparison.
