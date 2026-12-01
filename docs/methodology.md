# Methodology

## Task and labels

Each window is assigned a binary trial-level label: `Fxx` fall (1), `Dxx` ADL/non-fall (0). A whole-trial label is weak supervision: all windows of a fall trial are labeled fall even if most samples precede or follow the impact. No onset/offset annotation is fabricated.

## Windowing

The initial config uses 200 Hz, 2.0 s (400 samples), 50% overlap (200-sample stride). Windows are created within individual recordings; boundaries are never crossed. Shape is `(windows, time_steps, channels)`, normally `(N, 400, 6)`.

## Canonical channels and scaling

Canonical order is `acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z`. The SisFall adapter selects explicit raw indices and converts raw integer counts with configured factors. These assumptions must be checked against the archive readme and real-file inspection. The standardizer is fitted on training participants only and saved as JSON; it is reused for validation, test, and inference.

## Splits and leakage control

Participants are split into train/validation/test groups with deterministic seed 42. Every window from a participant is assigned to that participant's single split. `split_manifest.json` records participant IDs and the program asserts that the sets are disjoint. Normalization is fitted only on training-split windows. Validation loss selects the best checkpoint; the test split is only used after training.

## Model comparison

Both models consume the same normalized windows and two-class labels. CNN-LSTM uses temporal convolutions followed by an LSTM. Mamba-inspired uses input projection and a stack of gated state-space recurrences with input-dependent decay/injection and residual connections. It is a simplified, ordinary PyTorch implementation, not the official Mamba implementation.

## Evaluation

Report accuracy, per-class precision/recall/F1, macro/weighted F1, fall sensitivity, false-positive rate, confusion matrix, and ROC-AUC / average precision where both classes are present. Measure CPU latency using a monotonic high-resolution timer after warm-up and repeat measurements for a single window. Report median and tail percentiles, model parameter count, checkpoint size, environment, and window duration. Window-level metrics do not equal event-level performance.
