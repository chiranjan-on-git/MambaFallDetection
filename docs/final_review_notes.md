# Final review / demonstration notes

## Suggested 7–10 minute demo

1. State the research question: compare CNN-LSTM with a lightweight Mamba-inspired selective state-space model for recorded IMU windows.
2. Show `docs/dataset_card.md`; disclose whether the real SisFall archive was downloaded, the exact version and provenance, and that falls are simulated.
3. Run `python -m scripts.inspect_dataset --data-root data/raw/SisFall` and discuss observed file/column/subject counts.
4. Show `configs/data.yaml`, then run the preparation command. Open `split_manifest.json` to show subject-wise disjoint sets and training-only scaler provenance.
5. Explain the CNN-LSTM architecture and distinguish the custom Mamba-inspired recurrence from official Mamba.
6. Show the actual training logs, test metrics, confusion matrices, and CPU benchmark outputs. Discuss missed falls and false positives, not accuracy alone.
7. Launch Streamlit, upload a properly converted canonical CSV, show signal plots and probability/latency outputs.
8. End with limitations: simulated falls, weak trial labels, participant generalization, no live wearable or embedded validation, and no clinical readiness.

## Evidence checklist

- [ ] Dataset archive name/version, download date, checksum, terms and observed file counts recorded.
- [ ] `pytest -q` output saved.
- [ ] Both smoke training runs complete.
- [ ] Both full training runs complete on real SisFall.
- [ ] Both models evaluated on the same untouched test participants.
- [ ] Actual metric JSON, CSV and plots exist and are inspected.
- [ ] CPU environment and latency methodology included in report.
- [ ] Dashboard startup and inference with a valid recording verified.

Do not tick an item unless it has been executed and checked.
