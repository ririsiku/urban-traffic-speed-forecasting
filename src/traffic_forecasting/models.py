"""PyTorch models used in the project."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiffusionConv(nn.Module):
    """Graph diffusion convolution used by the ST-GNN model."""

    def __init__(self, channels_in: int, channels_out: int, order: int) -> None:
        super().__init__()
        self.order = order
        self.projection = nn.Conv2d(channels_in * (order + 1), channels_out, kernel_size=(1, 1))

    @staticmethod
    def nconv(x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bcnt,nm->bcmt", x, adjacency)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        outputs = [x]
        x_k = x
        for _ in range(self.order):
            x_k = self.nconv(x_k, adjacency)
            outputs.append(x_k)
        return self.projection(torch.cat(outputs, dim=1))


class STGNN(nn.Module):
    """A compact Graph-WaveNet-style ST-GNN for road-network forecasting."""

    def __init__(
        self,
        num_nodes: int,
        adjacency: np.ndarray,
        input_channels: int = 1,
        exog_dim: int = 0,
        residual_channels: int = 32,
        dilation_channels: int = 32,
        skip_channels: int = 64,
        end_channels: int = 128,
        kernel_size: int = 2,
        blocks: int = 2,
        layers_per_block: int = 2,
        graph_order: int = 2,
        adaptive_emb_dim: int = 10,
        exog_hidden_channels: int = 32,
    ) -> None:
        super().__init__()
        self.num_nodes = num_nodes
        self.exog_dim = exog_dim
        self.register_buffer("adj_fixed", torch.as_tensor(adjacency, dtype=torch.float32))

        self.node_emb1 = nn.Parameter(torch.randn(num_nodes, adaptive_emb_dim))
        self.node_emb2 = nn.Parameter(torch.randn(adaptive_emb_dim, num_nodes))

        self.start_conv = nn.Conv2d(input_channels, residual_channels, kernel_size=(1, 1))
        self.exog_encoder: nn.Module | None = None
        if exog_dim > 0:
            self.exog_encoder = nn.Sequential(
                nn.Conv1d(exog_dim, exog_hidden_channels, kernel_size=1),
                nn.ReLU(),
                nn.Conv1d(exog_hidden_channels, residual_channels, kernel_size=1),
            )

        self.temporal_blocks = nn.ModuleList()
        self.graph_convs = nn.ModuleList()
        self.residual_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()

        receptive_field = 1
        dilation = 1
        for _ in range(blocks):
            for _ in range(layers_per_block):
                self.temporal_blocks.append(
                    nn.Conv2d(
                        residual_channels,
                        dilation_channels * 2,
                        kernel_size=(1, kernel_size),
                        dilation=(1, dilation),
                    )
                )
                self.graph_convs.append(DiffusionConv(dilation_channels, residual_channels, graph_order))
                self.residual_convs.append(nn.Conv2d(dilation_channels, residual_channels, kernel_size=(1, 1)))
                self.skip_convs.append(nn.Conv2d(dilation_channels, skip_channels, kernel_size=(1, 1)))
                self.batch_norms.append(nn.BatchNorm2d(residual_channels))
                receptive_field += (kernel_size - 1) * dilation
                dilation *= 2
        self.receptive_field = receptive_field

        self.end_conv_1 = nn.Conv2d(skip_channels, end_channels, kernel_size=(1, 1))
        self.end_conv_2 = nn.Conv2d(end_channels, 1, kernel_size=(1, 1))

    def forward(self, x_traffic: torch.Tensor, x_exog: torch.Tensor | None = None) -> torch.Tensor:
        # x_traffic: (batch, num_nodes, 1, time_window)
        x = x_traffic.permute(0, 2, 1, 3)  # (batch, channels, nodes, time)
        if x.size(-1) < self.receptive_field:
            x = F.pad(x, (self.receptive_field - x.size(-1), 0, 0, 0))

        adaptive_adj = torch.softmax(F.relu(self.node_emb1 @ self.node_emb2), dim=1)
        adjacency = 0.5 * self.adj_fixed + 0.5 * adaptive_adj

        x = self.start_conv(x)
        if self.exog_encoder is not None and x_exog is not None:
            exog = self.exog_encoder(x_exog)
            if exog.size(-1) < x.size(-1):
                exog = F.pad(exog, (x.size(-1) - exog.size(-1), 0))
            elif exog.size(-1) > x.size(-1):
                exog = exog[..., -x.size(-1) :]
            x = x + exog.unsqueeze(2).repeat(1, 1, self.num_nodes, 1)

        skip = None
        for temporal, graph_conv, residual_conv, skip_conv, batch_norm in zip(
            self.temporal_blocks,
            self.graph_convs,
            self.residual_convs,
            self.skip_convs,
            self.batch_norms,
        ):
            z = temporal(x)
            filter_part, gate_part = torch.chunk(z, chunks=2, dim=1)
            z = torch.tanh(filter_part) * torch.sigmoid(gate_part)

            s = skip_conv(z)
            skip = s if skip is None else skip[..., -s.size(-1) :] + s

            x = graph_conv(z, adjacency) + residual_conv(z)
            x = batch_norm(x)

        out = F.relu(skip)
        out = F.relu(self.end_conv_1(out))
        out = self.end_conv_2(out)
        return out[:, 0, :, -1]  # (batch, num_nodes)


class LSTMRegressor(nn.Module):
    """A many-to-one LSTM regression baseline for one road segment."""

    def __init__(self, input_size: int, hidden_size: int = 96, num_layers: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])
