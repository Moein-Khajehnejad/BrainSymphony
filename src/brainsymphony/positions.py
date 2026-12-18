"""Temporal and spatial positional encodings."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(
        self,
        dim: int,
        max_len: int = 5000,
        dropout: float = 0.1,
        initial_scale: float = 0.1,
    ):
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be positive, but received {dim}.")
        if max_len <= 0:
            raise ValueError(f"max_len must be positive, but received {max_len}.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), but received {dropout}.")
        self.dim = dim
        self.max_len = max_len
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim)
        )
        pe = torch.zeros(max_len, dim, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div_term)
        if dim > 1:
            num_cos_dims = pe[:, 1::2].shape[1]
            pe[:, 1::2] = torch.cos(position * div_term[:num_cos_dims])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)
        self.alpha = nn.Parameter(torch.tensor(float(initial_scale)))
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, position_offset: int = 0):
        if x.ndim != 3:
            raise ValueError(
                f"SinusoidalPositionalEncoding expects an input with shape (B, T, D), but received {tuple(x.shape)}."
            )
        (_, seq_len, embed_dim) = x.shape
        if embed_dim != self.dim:
            raise ValueError(
                f"Expected embedding dimension {self.dim}, but received {embed_dim}."
            )
        if position_offset < 0:
            raise ValueError(
                f"position_offset must be non-negative, but received {position_offset}."
            )
        end_position = position_offset + seq_len
        if end_position > self.max_len:
            raise ValueError(
                f"The requested positions end at {end_position}, but max_len={self.max_len}. Increase max_len when constructing SinusoidalPositionalEncoding."
            )
        pe = self.pe[:, position_offset:end_position, :].to(dtype=x.dtype)
        alpha = self.alpha.to(dtype=x.dtype)
        positional_component = alpha * pe
        x_encoded = self.norm(x + positional_component)
        x_encoded = self.dropout(x_encoded)
        return (x_encoded, positional_component)


class LearnablePositionalEncoding(nn.Module):
    def __init__(
        self, dim: int, num_rois: int, dropout: float = 0.1, init_std: float = 0.02
    ):
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be positive, but received {dim}.")
        if num_rois <= 0:
            raise ValueError(f"num_rois must be positive, but received {num_rois}.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), but received {dropout}.")
        if init_std <= 0:
            raise ValueError(f"init_std must be positive, but received {init_std}.")
        self.dim = dim
        self.num_rois = num_rois
        self.pe = nn.Parameter(torch.empty(1, num_rois, dim))
        nn.init.trunc_normal_(self.pe, mean=0.0, std=init_std)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError(
                f"LearnablePositionalEncoding expects input with shape (B, R, D), but received {tuple(x.shape)}."
            )
        (_, num_rois, embed_dim) = x.shape
        if embed_dim != self.dim:
            raise ValueError(
                f"Expected embedding dimension {self.dim}, but received {embed_dim}."
            )
        if num_rois != self.num_rois:
            raise ValueError(
                f"Expected exactly {self.num_rois} ROIs, but received {num_rois}. This may indicate a parcellation or ROI-ordering mismatch."
            )
        pe = self.pe.to(dtype=x.dtype)
        x_encoded = x + pe
        x_encoded = self.norm(x_encoded)
        x_encoded = self.dropout(x_encoded)
        return (x_encoded, pe)


@torch.no_grad()
def functional_gradients(signal: torch.Tensor, components: int, reference=None):
    """Normalized-angle spectral coordinates aligned to a fixed ROI reference.

    signal is (B, R, T). reference, when supplied, is (R, K) and must
    be fixed independently of reconstruction targets. Without a reference,
    a deterministic orthonormal cosine basis defines the coordinate frame.
    """
    batch, regions, _ = signal.shape
    if not 1 <= components < regions:
        raise ValueError("num_gradients must lie between 1 and num_rois - 1.")
    with torch.autocast(device_type=signal.device.type, enabled=False):
        x = signal.float()
        x = x - x.mean(-1, keepdim=True)
        x = F.normalize(x, dim=-1, eps=1e-8)
        fc = x @ x.transpose(-1, -2)
        profiles = F.normalize(fc, dim=-1, eps=1e-8)
        similarity = (profiles @ profiles.transpose(-1, -2)).clamp(-1, 1)
        affinity = 1 - torch.acos(similarity) / math.pi
        degree = affinity.sum(-1).clamp_min(1e-8).rsqrt()
        operator = degree.unsqueeze(-1) * affinity * degree.unsqueeze(-2)
        _, vectors = torch.linalg.eigh(operator)
        coordinates = vectors[..., -components - 1 : -1].flip(-1)
        if reference is None:
            roi = torch.arange(regions, device=x.device, dtype=x.dtype) + 0.5
            frequency = torch.arange(1, components + 1, device=x.device, dtype=x.dtype)
            basis = torch.cos(math.pi * roi[:, None] * frequency[None, :] / regions)
            reference = torch.linalg.qr(basis, mode="reduced").Q
        reference = reference.to(device=x.device, dtype=x.dtype)
        if (
            reference.shape != (regions, components)
            or not torch.isfinite(reference).all()
        ):
            raise ValueError("reference must be a finite (R, K) tensor.")
        left, _, right = torch.linalg.svd(coordinates.transpose(-1, -2) @ reference)
        return coordinates @ (left @ right)


class GradientPositionalEncoding(nn.Module):
    """Gradient-only or gradient-plus-learned ROI positions."""

    def __init__(self, dim, num_rois, num_gradients, mode, dropout=0.1):
        super().__init__()
        if mode not in {"gradient", "mixed"}:
            raise ValueError("positional_mode must be learnable, gradient, or mixed.")
        if not 1 <= num_gradients < num_rois:
            raise ValueError("num_gradients must lie between 1 and num_rois - 1.")
        self.mode = mode
        self.num_gradients = num_gradients
        self.projection = nn.Linear(num_gradients, dim)
        if mode == "mixed":
            self.pe = nn.Parameter(torch.empty(1, num_rois, dim))
            nn.init.trunc_normal_(self.pe, std=0.02)
            self.fusion = nn.Sequential(
                nn.Linear(2 * dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim)
            )
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens, observed_signal, gradient_maps=None):
        if gradient_maps is None:
            gradients = functional_gradients(observed_signal, self.num_gradients)
        else:
            gradients = gradient_maps
            batch, regions = tokens.shape[:2]
            if gradients.ndim == 2:
                gradients = gradients.unsqueeze(0).expand(batch, -1, -1)
            if gradients.shape != (batch, regions, self.num_gradients):
                raise ValueError(
                    "gradient_maps must have shape (R, K) or (B, R, K) matching this model."
                )
            if not torch.isfinite(gradients).all():
                raise ValueError("gradient_maps must be finite.")
            gradients = gradients.detach()
        position = self.projection(
            gradients.to(device=tokens.device, dtype=tokens.dtype)
        )
        if self.mode == "mixed":
            learned = self.pe.expand(tokens.shape[0], -1, -1).to(dtype=tokens.dtype)
            position = self.fusion(torch.cat([position, learned], dim=-1))
        return self.dropout(self.norm(tokens + position)), position
