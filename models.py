from __future__ import annotations

from typing import Iterable, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureMaskAttention(nn.Module):
    """Feature-wise random masking with learnable attention weights."""

    def __init__(self, in_dim: int, attn_mode: str = "sum", mask_prob: float = 0.2) -> None:
        """
        Args:
            in_dim: Feature dimension.
            attn_mode: "sum" returns a single scalar per sample, "weighted" returns a feature vector.
            mask_prob: Probability of masking each feature during training.
        """
        super().__init__()
        self.in_dim = in_dim
        self.attn_fc = nn.Linear(in_dim, in_dim)
        self.attn_mode = attn_mode
        self.mask_prob = mask_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (batch_size, in_dim).
        """
        if self.training and self.mask_prob > 0.0:
            mask = torch.bernoulli(torch.ones_like(x) * (1.0 - self.mask_prob))
            x = x * mask

        logits = self.attn_fc(x)
        alpha = F.softmax(logits, dim=-1)
        x_weighted = x * alpha

        if self.attn_mode == "sum":
            out = torch.sum(x_weighted, dim=-1, keepdim=True)
            return out
        if self.attn_mode == "weighted":
            return x_weighted
        raise ValueError("Unsupported attn_mode. Use 'sum' or 'weighted'.")


class MLP(nn.Module):
    """Multi-layer perceptron for tabular regression."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] | None = None,
        dropout_rate: float = 0.3,
    ) -> None:
        super().__init__()
        if hidden_dims is None:
            hidden_dims = (256, 128, 64)

        layers: List[nn.Module] = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class ConcreteStrengthCNN(nn.Module):
    """1D CNN model for tabular inputs treated as short sequences."""

    def __init__(self, input_dim: int, dropout_rate: float = 0.3) -> None:
        super().__init__()

        self.conv_layers = nn.ModuleList(
            [
                nn.Conv1d(1, 32, kernel_size=3, padding=1),
                nn.Conv1d(32, 64, kernel_size=3, padding=1),
                nn.Conv1d(64, 128, kernel_size=3, padding=1),
            ]
        )

        self.batch_norms = nn.ModuleList(
            [
                nn.BatchNorm1d(32),
                nn.BatchNorm1d(64),
                nn.BatchNorm1d(128),
            ]
        )

        self.adaptive_pool = nn.AdaptiveAvgPool1d(1)

        self.classifier = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)
        for conv, bn in zip(self.conv_layers, self.batch_norms):
            x = F.relu(bn(conv(x)))

        x = self.adaptive_pool(x).squeeze(-1)
        x = self.classifier(x)
        return x


class ConcreteStrengthLSTM(nn.Module):
    """Bidirectional LSTM model over a synthetic temporal dimension."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout_rate: float = 0.3,
    ) -> None:
        super().__init__()

        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.lstm = nn.LSTM(
            hidden_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=dropout_rate,
            bidirectional=True,
        )

        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim * 2, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = x.shape
        x_proj = self.input_projection(x)
        x_seq = x_proj.unsqueeze(1).expand(-1, seq_len, -1)
        lstm_out, _ = self.lstm(x_seq)
        pooled = torch.mean(lstm_out, dim=1)
        return self.regressor(pooled)


class TabFPN(nn.Module):
    """Tabular feature pyramid network."""

    def __init__(self, input_dim: int, dropout_rate: float = 0.3) -> None:
        super().__init__()

        self.bottom_up = nn.ModuleList(
            [
                self._make_layer(input_dim, 128),
                self._make_layer(128, 256),
                self._make_layer(256, 512),
            ]
        )

        self.top_down = nn.ModuleList(
            [
                nn.Linear(512, 256),
                nn.Linear(256, 128),
            ]
        )

        self.final_regressor = nn.Sequential(
            nn.Linear(128 + 256 + 512, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 1),
        )

    @staticmethod
    def _make_layer(in_dim: int, out_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = []
        for layer in self.bottom_up:
            x = layer(x)
            features.append(x)

        top_features: List[torch.Tensor] = []
        current = features[-1]
        top_features.append(current)

        for i, td_layer in enumerate(self.top_down):
            current = td_layer(current)
            if i < len(features) - 1:
                current = current + features[-(i + 2)]
            top_features.append(current)

        merged_features = torch.cat(top_features, dim=1)
        return self.final_regressor(merged_features)


class CNNLSTMAttention(nn.Module):
    """CNN + LSTM + multi-head self-attention hybrid model."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, dropout_rate: float = 0.3) -> None:
        super().__init__()

        self.conv_layers = nn.ModuleList(
            [
                nn.Conv1d(1, 32, kernel_size=3, padding=1),
                nn.Conv1d(32, 64, kernel_size=3, padding=1),
            ]
        )
        self.batch_norms = nn.ModuleList(
            [
                nn.BatchNorm1d(32),
                nn.BatchNorm1d(64),
            ]
        )

        self.cnn_projection = nn.Linear(64 * input_dim, hidden_dim)

        self.lstm = nn.LSTM(
            hidden_dim,
            hidden_dim,
            2,
            batch_first=True,
            dropout=dropout_rate,
            bidirectional=True,
        )

        self.attention = nn.MultiheadAttention(
            hidden_dim * 2,
            num_heads=8,
            dropout=dropout_rate,
        )

        self.layer_norm = nn.LayerNorm(hidden_dim * 2)

        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim * 2, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, input_dim = x.shape

        x_cnn = x.unsqueeze(1)
        for conv, bn in zip(self.conv_layers, self.batch_norms):
            x_cnn = F.relu(bn(conv(x_cnn)))

        x_flat = x_cnn.view(batch_size, -1)
        x_proj = self.cnn_projection(x_flat)

        seq_len = input_dim
        x_seq = x_proj.unsqueeze(1).expand(-1, seq_len, -1)

        lstm_out, _ = self.lstm(x_seq)

        lstm_out_t = lstm_out.transpose(0, 1)
        attn_out, _ = self.attention(lstm_out_t, lstm_out_t, lstm_out_t)
        attn_out = attn_out.transpose(0, 1)

        lstm_out = self.layer_norm(lstm_out + attn_out)
        pooled = torch.mean(lstm_out, dim=1)
        return self.regressor(pooled)


class CNNLSTMFeatureMaskAttention(nn.Module):
    """CNN + LSTM + FeatureMaskAttention hybrid model."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, dropout_rate: float = 0.3) -> None:
        super().__init__()

        self.conv_layers = nn.ModuleList(
            [
                nn.Conv1d(1, 32, kernel_size=3, padding=1),
                nn.Conv1d(32, 64, kernel_size=3, padding=1),
            ]
        )
        self.batch_norms = nn.ModuleList(
            [
                nn.BatchNorm1d(32),
                nn.BatchNorm1d(64),
            ]
        )

        self.cnn_projection = nn.Linear(64 * input_dim, hidden_dim)

        self.lstm = nn.LSTM(
            hidden_dim,
            hidden_dim,
            2,
            batch_first=True,
            dropout=dropout_rate,
            bidirectional=True,
        )

        self.feature_mask_attention = FeatureMaskAttention(
            in_dim=hidden_dim * 2,
            attn_mode="weighted",
            mask_prob=0.15,
        )

        self.layer_norm = nn.LayerNorm(hidden_dim * 2)

        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim * 2, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, input_dim = x.shape

        x_cnn = x.unsqueeze(1)
        for conv, bn in zip(self.conv_layers, self.batch_norms):
            x_cnn = F.relu(bn(conv(x_cnn)))

        x_flat = x_cnn.view(batch_size, -1)
        x_proj = self.cnn_projection(x_flat)

        seq_len = input_dim
        x_seq = x_proj.unsqueeze(1).expand(-1, seq_len, -1)

        lstm_out, _ = self.lstm(x_seq)
        pooled = torch.mean(lstm_out, dim=1)

        attended = self.feature_mask_attention(pooled)
        attended = self.layer_norm(pooled + attended)
        return self.regressor(attended)


