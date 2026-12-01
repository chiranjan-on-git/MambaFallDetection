# Acceptance matrix

Statuses are based on commands actually executed in the build environment, not intended behavior. Environment: Linux x86_64, Python 3.13.5, CPU-only PyTorch 2.10.0. This is not the requested M1 Mac.

| Requirement | Status | Evidence / remaining work |
|---|---|---|
| Repository, configs, scripts, docs | completed | Files in repository; Python source compilation passed. |
| SisFall inspector and filename-based parser | completed (implementation), blocked (real validation) | Synthetic parser tests pass; real archive absent. |
| Verify real sensor columns, units, scale factors, labels | blocked | Need actual archive and its readme; assumptions are explicitly documented and configurable. |
| Fixed windows that do not cross recording boundaries | completed | Unit test passes; 400-step windows at default 200 Hz. |
| Subject-wise split and disjointness assertion | completed | Synthetic split test passes; manifest stores subject IDs. |
| Training-only scaler | completed | Test checks scaler fit subject set equals training subjects. |
| CNN-LSTM implementation | completed | Forward/backward/save-load test and 2-epoch synthetic smoke training passed. |
| Mamba-inspired selective state-space implementation | completed | Forward/backward/save-load test and 2-epoch synthetic smoke training passed. Not official Mamba. |
| Real SisFall training and comparable research metrics | blocked | Dataset unavailable; no real results claimed. |
| Test metrics, plots and benchmark scripts | completed (implementation), pending real run | Per-model evaluation code executed on synthetic smoke data; full comparison plotting command not yet run end-to-end in the project root with trained real-data checkpoints. |
| Inference API and saved scaler/checkpoint path | completed | Added checkpoint + scaler inference integration test; 7 tests pass. |
| Streamlit dashboard source | completed (implementation), blocked (runtime verification) | Python compilation passes; Streamlit package unavailable and installation blocked by network/DNS. |
| Apple Silicon install and CPU execution | not completed | Build environment is Linux x86_64; user must run commands on Mac. No CUDA requirement in code. |
| Optional ONNX / quantization | not completed | Optional and not required for core workflow; not tested. |
| Automated tests | completed | `PYTHONPATH=src:. pytest -q` -> 7 passed. |
| End-to-end smoke training | completed | Synthetic-only, two epochs per model; details in `results/logs/synthetic_smoke_test.json`. |
| Real-data parser smoke test | blocked | No real data. |
| Dashboard startup test | blocked | Streamlit unavailable in build environment. |
| ZIP archive | completed | `MambaFallDetection.zip` in the parent output directory. |
