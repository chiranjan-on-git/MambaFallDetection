# Architecture

## Data path

Raw SisFall trial files → structural parser/inspection → explicit sensor-column selection and unit conversion → fixed windows within each recording → participant-level split → training-only standardization → common `WindowDataset` → classifier training → best validation-loss checkpoint → test metrics/plots/CPU benchmark → Streamlit prerecorded-data inference.

## CNN-LSTM baseline

Input `(batch, time, 6)` is transposed for Conv1D temporal feature extraction. Convolution blocks use batch normalization, GELU, and max pooling. The resulting time sequence is passed through an LSTM and its final time-step representation enters a dropout/two-logit head.

## MambaInspiredClassifier

Input is projected to model width `d_model`. Each block normalizes and projects features into an input branch and gate. At each timestep, a sigmoid-projected positive `delta` controls state decay/injection, `B` projects the input to state space, and a learned stable diagonal decay is applied. A state-to-output projection and gate produce timestep features; the block adds a residual. The classifier normalizes and mean-pools time before a two-class head.

This is intentionally named **Mamba-inspired**. It is a transparent selective gated recurrence and does not reproduce all details of the official Mamba architecture, its optimized scan kernels, or its exact parameterization. The Python time-step loop favors compatibility and clarity over speed; benchmark latency before making efficiency claims.

## Runtime and files

PyTorch CPU is the supported baseline. Checkpoints include state dict, config, best epoch/validation loss, and history. The scaler JSON stores six means and standard deviations. Dashboard inference uses the checkpoint config's window duration and the same scaler.
