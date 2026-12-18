"""Signed graph attention and masked edge reconstruction."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class SignedGraphBlock(nn.Module):
    def __init__(self, hidden_dim, num_heads, dropout, stable_attention=False):
        super().__init__()
        self.stable_attention = stable_attention
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"
        self.q_linear = nn.Linear(hidden_dim, hidden_dim)
        self.k_linear = nn.Linear(hidden_dim, hidden_dim)
        self.v_linear = nn.Linear(hidden_dim, hidden_dim)
        self.out_linear = nn.Linear(hidden_dim, hidden_dim)
        self.layer_norm1 = nn.LayerNorm(hidden_dim)
        self.layer_norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.ReLU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def signed_attention(self, Q, K, V, attention_weights):
        (batch_size, num_nodes) = (Q.size(0), Q.size(1))
        Q = Q.view(batch_size, num_nodes, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, num_nodes, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, num_nodes, self.num_heads, self.head_dim).transpose(1, 2)
        QK = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attention_scores = torch.zeros_like(QK)
        for b in range(batch_size):
            for w in attention_weights[b]:
                scaled_QK = QK[b : b + 1] * w.unsqueeze(0).unsqueeze(0)
                sign = torch.sign(scaled_QK)
                abs_scaled_QK = torch.abs(scaled_QK)
                if self.stable_attention:
                    attention = sign * F.softmax(abs_scaled_QK, dim=-1)
                else:
                    exp_abs = torch.exp(abs_scaled_QK)
                    attention = (
                        sign
                        * exp_abs
                        / (torch.sum(exp_abs, dim=-1, keepdim=True) + 1e-10)
                    )
                attention_scores[b : b + 1] += attention
            attention_scores[b : b + 1] /= len(attention_weights[b])
        attention_scores = self.dropout(attention_scores)
        output = torch.matmul(attention_scores, V)
        output = (
            output.transpose(1, 2)
            .contiguous()
            .view(batch_size, num_nodes, self.hidden_dim)
        )
        output = self.out_linear(output)
        return (output, attention_scores)

    def forward(self, x, attention_weights):
        Q = self.q_linear(x)
        K = self.k_linear(x)
        V = self.v_linear(x)
        (attention_output, attention_scores) = self.signed_attention(
            Q, K, V, attention_weights
        )
        x = self.layer_norm1(x + attention_output)
        ffn_output = self.ffn(x)
        ffn_output = self.dropout(ffn_output)
        x = self.layer_norm2(x + ffn_output)
        return (x, attention_scores)


class StructuralEncoder(nn.Module):
    """Encode (B, R, R) weighted graphs; True marks observed edges.

    Node features and attention are constructed exclusively from observed
    adjacency values. Undirected masking hides both orientations together.
    """

    def __init__(
        self,
        num_rois,
        dim=128,
        num_layers=8,
        num_heads=4,
        dropout=0.2,
        directed=False,
        attention_type="first_hop",
        max_hops=2,
        diffusion_theta=0.1,
    ):
        super().__init__()
        if attention_type not in {"first_hop", "multi_hop", "diffusion"}:
            raise ValueError(
                "attention_type must be first_hop, multi_hop, or diffusion."
            )
        if not isinstance(max_hops, int) or max_hops < 1:
            raise ValueError("max_hops must be a positive integer.")
        if not math.isfinite(diffusion_theta) or diffusion_theta < 0:
            raise ValueError("diffusion_theta must be finite and nonnegative.")
        self.attention_type = attention_type
        self.max_hops = max_hops
        self.diffusion_theta = diffusion_theta
        self.num_rois = num_rois
        self.directed = directed
        self.input_projection = nn.Linear(num_rois, dim)
        self.positions = nn.Parameter(torch.randn(1, num_rois, dim))
        self.layers = nn.ModuleList(
            [
                SignedGraphBlock(
                    dim,
                    num_heads,
                    dropout,
                    stable_attention=attention_type != "first_hop",
                )
                for _ in range(num_layers)
            ]
        )
        self.edge_decoder = nn.Sequential(
            nn.Linear(2 * dim, 512),
            nn.ReLU(),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def visibility(self, adjacency, visible_edges=None):
        if adjacency.ndim != 3 or adjacency.shape[1:] != (self.num_rois, self.num_rois):
            raise ValueError("Adjacency must have shape (B, R, R) matching num_rois.")
        if not torch.isfinite(adjacency).all():
            raise ValueError("Adjacency must be finite.")
        if not self.directed and not torch.allclose(
            adjacency, adjacency.transpose(-1, -2), atol=1e-5
        ):
            raise ValueError("Undirected adjacency must be symmetric.")
        visible = (
            torch.ones_like(adjacency, dtype=torch.bool)
            if visible_edges is None
            else visible_edges.to(device=adjacency.device, dtype=torch.bool)
        )
        if visible.shape != adjacency.shape:
            raise ValueError("visible_edges must match adjacency shape.")
        if not self.directed:
            visible = visible & visible.transpose(-1, -2)
        return visible

    def sample_visibility(self, adjacency, ratio=0.2):
        if not 0 < ratio < 1:
            raise ValueError("Edge mask ratio must lie strictly between zero and one.")
        regions = self.num_rois
        candidate = torch.ones(
            regions, regions, device=adjacency.device, dtype=torch.bool
        )
        if not self.directed:
            candidate = candidate.triu()
        pairs = candidate.nonzero()
        if len(pairs) < 2:
            raise ValueError("At least two candidate edges are required.")
        count = max(1, min(len(pairs) - 1, round(ratio * len(pairs))))
        visible = torch.ones_like(adjacency, dtype=torch.bool)
        for b in range(len(adjacency)):
            selected = pairs[
                torch.randperm(len(pairs), device=adjacency.device)[:count]
            ]
            visible[b, selected[:, 0], selected[:, 1]] = False
            if not self.directed:
                visible[b, selected[:, 1], selected[:, 0]] = False
        return self.visibility(adjacency, visible)

    def graph_weights(self, observed):
        """Construct graph attention weights exclusively from observed edges."""
        if self.attention_type == "first_hop":
            return [[observed[b]] for b in range(len(observed))]
        weights = []
        for adjacency in observed:
            if self.attention_type == "multi_hop":
                hops = [adjacency]
                power = adjacency
                for _ in range(1, self.max_hops):
                    power = power @ adjacency
                    power = power / (power.norm() + 1e-8)
                    hops.append(power)
                weights.append(hops)
            else:
                degree = adjacency.abs().sum(dim=1)
                inverse = torch.diag((degree + 1e-10).rsqrt())
                normalized = inverse @ adjacency @ inverse
                diffusion = torch.eye(
                    self.num_rois, device=adjacency.device, dtype=adjacency.dtype
                )
                power = normalized
                for hop in range(1, 10):
                    diffusion = diffusion + self.diffusion_theta**hop * power
                    power = power @ normalized
                weights.append([diffusion])
        return weights

    def decode(self, tokens):
        # Decode one row at a time to bound intermediate edge-feature memory.
        rows = []
        for i in range(self.num_rois):
            source = tokens[:, i : i + 1].expand(-1, self.num_rois, -1)
            rows.append(self.edge_decoder(torch.cat([source, tokens], -1)).squeeze(-1))
        return torch.stack(rows, 1)

    def forward(
        self, adjacency, visible_edges=None, reconstruct=True, return_attention=False
    ):
        visible = self.visibility(adjacency, visible_edges)
        observed = torch.where(visible, adjacency, torch.zeros_like(adjacency))
        tokens = self.input_projection(observed) + self.positions
        maps = []
        attention_weights = self.graph_weights(observed)
        for layer in self.layers:
            tokens, attention = layer(tokens, attention_weights)
            if return_attention:
                maps.append(attention)
        return {
            "tokens": tokens,
            "reconstruction": self.decode(tokens) if reconstruct else None,
            "attention": maps if return_attention else None,
        }

    def reconstruction_loss(self, adjacency, visible_edges):
        visible = self.visibility(adjacency, visible_edges)
        hidden = ~visible
        if not hidden.any():
            raise ValueError("At least one edge must be hidden.")
        output = self(adjacency, visible)
        return F.mse_loss(output["reconstruction"][hidden], adjacency[hidden])
