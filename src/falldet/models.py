"""Lightweight fall-detection classifiers.

MambaInspiredClassifier is a custom selective-state-space-inspired model,
not an implementation of the official Mamba architecture.
"""

import torch
from torch import nn
import torch.nn.functional as F


class CNNLSTMClassifier(nn.Module):
    def __init__(
        self,
        channels=6,
        conv_channels=(32, 64),
        kernel_size=5,
        lstm_hidden_size=64,
        lstm_layers=1,
        dropout=0.2,
        num_classes=2,
    ):
        super().__init__()

        layers = []
        in_ch = channels

        for out_ch in conv_channels:
            layers.extend([
                nn.Conv1d(
                    in_ch,
                    out_ch,
                    kernel_size,
                    padding=kernel_size // 2,
                ),
                nn.BatchNorm1d(out_ch),
                nn.GELU(),
                nn.MaxPool1d(2),
            ])
            in_ch = out_ch

        self.conv = nn.Sequential(*layers)

        self.lstm = nn.LSTM(
            input_size=in_ch,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden_size, num_classes),
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.conv(x).transpose(1, 2)
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


class SelectiveStateSpaceBlock(nn.Module):
    """Input-dependent diagonal recurrence using standard PyTorch operations.

    This is a transparent experimental state-space block, not official Mamba.
    """

    def __init__(self, d_model=48, d_state=16, dropout=0.1):
        super().__init__()

        self.norm = nn.LayerNorm(d_model)

        self.in_proj = nn.Linear(d_model, 2 * d_model)
        self.delta_proj = nn.Linear(d_model, d_state)
        self.B_proj = nn.Linear(d_model, d_state)
        self.C_proj = nn.Linear(d_state, d_model)

        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

        self.log_A = nn.Parameter(torch.zeros(d_state))

    def forward(self, x):
        residual = x
        z = self.norm(x)

        u, gate = self.in_proj(z).chunk(2, dim=-1)

        # Positive input-dependent step sizes.
        delta = torch.sigmoid(self.delta_proj(z))

        # Input-dependent state injection.
        B = torch.tanh(self.B_proj(u))

        # Stable diagonal decay coefficients.
        A = torch.exp(
            -F.softplus(self.log_A)
        ).view(1, -1)

        state = torch.zeros(
            x.shape[0],
            self.log_A.numel(),
            device=x.device,
            dtype=x.dtype,
        )

        outputs = []

        for t in range(x.shape[1]):
            dt = delta[:, t, :]
            state = (1.0 - dt * A) * state + dt * B[:, t, :]

            read = self.C_proj(state)
            read = read * torch.sigmoid(gate[:, t, :])
            outputs.append(read)

        y = torch.stack(outputs, dim=1)

        return residual + self.dropout(self.out_proj(y))


class MambaInspiredClassifier(nn.Module):
    def __init__(
        self,
        channels=6,
        d_model=48,
        d_state=16,
        n_blocks=2,
        dropout=0.1,
        num_classes=2,
        temporal_stride=4,
    ):
        super().__init__()

        if temporal_stride < 1:
            raise ValueError("temporal_stride must be at least 1")

        self.temporal_stride = temporal_stride
        self.input_proj = nn.Linear(channels, d_model)

        self.blocks = nn.ModuleList([
            SelectiveStateSpaceBlock(d_model, d_state, dropout)
            for _ in range(n_blocks)
        ])

        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x):
        # x: batch x time x channels
        if self.temporal_stride > 1:
            x = F.avg_pool1d(
                x.transpose(1, 2),
                kernel_size=self.temporal_stride,
                stride=self.temporal_stride,
                ceil_mode=True,
            ).transpose(1, 2)

        x = self.input_proj(x)

        for block in self.blocks:
            x = block(x)

        x = self.norm(x).mean(dim=1)
        return self.head(x)


def build_model(config):
    name = config.get("model_name", "cnn_lstm")

    if name == "cnn_lstm":
        return CNNLSTMClassifier(
            channels=config.get("channels", 6),
            conv_channels=tuple(config.get("conv_channels", [32, 64])),
            kernel_size=config.get("kernel_size", 5),
            lstm_hidden_size=config.get("lstm_hidden_size", 64),
            lstm_layers=config.get("lstm_layers", 1),
            dropout=config.get("dropout", 0.2),
        )

    if name == "mamba_inspired":
        return MambaInspiredClassifier(
            channels=config.get("channels", 6),
            d_model=config.get("d_model", 48),
            d_state=config.get("d_state", 16),
            n_blocks=config.get("n_blocks", 2),
            dropout=config.get("dropout", 0.1),
            temporal_stride=config.get("temporal_stride", 4),
        )

    raise ValueError(
        f"Unknown model_name {name!r}; "
        "expected cnn_lstm or mamba_inspired"
    )