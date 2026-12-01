# Limitations

- No SisFall archive was available during initial implementation; real-data parsing and experiments remain unverified.
- Dataset column mapping and raw scale factors in `configs/data.yaml` are explicit starting assumptions and must be checked against the archive's own documentation and actual data before a scientific run.
- Whole-trial labels are weak: fall trials may include pre-fall/post-fall samples, and this code does not infer event boundaries.
- SisFall contains simulated falls; participant and trial distributions limit generalization.
- Overlapping windows are correlated; window-level metrics are not event-level metrics.
- The state-space classifier is Mamba-inspired, not the official Mamba architecture. Its Python loop may be slow on long sequences.
- CPU latency is Mac/software-side measurement only; no wearable, embedded board, battery, power, or thermal evaluation has been performed.
- The dashboard expects canonical units and sampling rate and does not automatically resample or infer unit conversion from arbitrary uploads.
- No clinical validation, safety certification, or real-world deployment claim is made.
- Optional ONNX export and quantization have not been validated.
