"""Independent temporal-token and ROI-token Transformer encoders."""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from .attention import TransformerBlock
from .positions import (
    GradientPositionalEncoding,
    LearnablePositionalEncoding,
    SinusoidalPositionalEncoding,
)


class TemporalTransformer(nn.Module):
    def __init__(
        self,
        num_rois: int,
        num_layers: int,
        dim: int,
        num_heads: int,
        mlp_dim: int,
        max_len: int = 5000,
        positional_dropout: float = 0.1,
        attention_dropout: float = 0.1,
        projection_dropout: float = 0.1,
        mlp_dropout: float = 0.1,
        qkv_bias: bool = True,
        layer_norm_eps: float = 1e-05,
    ):
        super().__init__()
        if num_rois <= 0:
            raise ValueError(f"num_rois must be positive, but received {num_rois}.")
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, but received {num_layers}.")
        if dim <= 0:
            raise ValueError(f"dim must be positive, but received {dim}.")
        if mlp_dim <= 0:
            raise ValueError(f"mlp_dim must be positive, but received {mlp_dim}.")
        if max_len <= 0:
            raise ValueError(f"max_len must be positive, but received {max_len}.")
        if dim % num_heads != 0:
            raise ValueError(
                f"dim ({dim}) must be divisible by num_heads ({num_heads})."
            )
        self.num_rois = num_rois
        self.num_layers = num_layers
        self.dim = dim
        self.max_len = max_len
        self.input_projection = nn.Linear(in_features=num_rois, out_features=dim)
        self.positional_encoding = SinusoidalPositionalEncoding(
            dim=dim, max_len=max_len, dropout=positional_dropout, initial_scale=0.1
        )
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    dim=dim,
                    num_heads=num_heads,
                    mlp_dim=mlp_dim,
                    attention_dropout=attention_dropout,
                    projection_dropout=projection_dropout,
                    mlp_dropout=mlp_dropout,
                    qkv_bias=qkv_bias,
                    layer_norm_eps=layer_norm_eps,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(normalized_shape=dim, eps=layer_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        valid_time_mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
        position_offset: int = 0,
    ) -> tuple[torch.Tensor, Optional[list[torch.Tensor]], torch.Tensor]:
        if x.ndim != 3:
            raise ValueError(
                f"TemporalTransformer expects x with shape (B, R, T), but received {tuple(x.shape)}."
            )
        (batch_size, num_rois, num_timepoints) = x.shape
        if num_rois != self.num_rois:
            raise ValueError(
                f"Expected {self.num_rois} ROIs, but received {num_rois}. This may indicate a parcellation or ROI-ordering mismatch."
            )
        if num_timepoints == 0:
            raise ValueError("The input must contain at least one time point.")
        if position_offset < 0:
            raise ValueError(
                f"position_offset must be non-negative, but received {position_offset}."
            )
        if position_offset + num_timepoints > self.max_len:
            raise ValueError(
                f"Temporal positions extend to {position_offset + num_timepoints}, but the configured max_len is {self.max_len}."
            )
        if valid_time_mask is not None:
            expected_shape = (batch_size, num_timepoints)
            if valid_time_mask.shape != expected_shape:
                raise ValueError(
                    f"valid_time_mask must have shape {expected_shape}, but received {tuple(valid_time_mask.shape)}."
                )
            valid_time_mask = valid_time_mask.to(device=x.device, dtype=torch.bool)
            if not valid_time_mask.any(dim=1).all():
                raise ValueError(
                    "Every sample must contain at least one valid time point."
                )
        x = x.transpose(1, 2)
        x = self.input_projection(x)
        (x, positional_component) = self.positional_encoding(
            x, position_offset=position_offset
        )
        if valid_time_mask is not None:
            x = x * valid_time_mask.unsqueeze(-1).to(dtype=x.dtype)
        attention_weights_all = [] if return_attention else None
        for layer in self.layers:
            (x, attention_weights) = layer(
                x,
                valid_token_mask=valid_time_mask,
                return_attention=return_attention,
                is_causal=False,
            )
            if return_attention:
                attention_weights_all.append(attention_weights)
        x = self.final_norm(x)
        if valid_time_mask is not None:
            x = x * valid_time_mask.unsqueeze(-1).to(dtype=x.dtype)
        return (x, attention_weights_all, positional_component)


class SpatialTransformer(nn.Module):
    def __init__(
        self,
        num_rois: int,
        time_steps: int,
        num_layers: int,
        dim: int,
        num_heads: int,
        mlp_dim: int,
        positional_dropout: float = 0.1,
        attention_dropout: float = 0.1,
        projection_dropout: float = 0.1,
        mlp_dropout: float = 0.1,
        qkv_bias: bool = True,
        layer_norm_eps: float = 1e-05,
        positional_init_std: float = 0.02,
        positional_mode: str = "learnable",
        num_gradients: int = 10,
    ):
        super().__init__()
        if num_rois <= 0:
            raise ValueError(f"num_rois must be positive, but received {num_rois}.")
        if time_steps <= 0:
            raise ValueError(f"time_steps must be positive, but received {time_steps}.")
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, but received {num_layers}.")
        if dim <= 0:
            raise ValueError(f"dim must be positive, but received {dim}.")
        if num_heads <= 0:
            raise ValueError(f"num_heads must be positive, but received {num_heads}.")
        if dim % num_heads != 0:
            raise ValueError(
                f"dim ({dim}) must be divisible by num_heads ({num_heads})."
            )
        if mlp_dim <= 0:
            raise ValueError(f"mlp_dim must be positive, but received {mlp_dim}.")
        self.num_rois = num_rois
        self.time_steps = time_steps
        self.num_layers = num_layers
        self.dim = dim
        self.input_projection = nn.Linear(in_features=time_steps, out_features=dim)
        if positional_mode == "learnable":
            self.positional_encoding = LearnablePositionalEncoding(
                dim=dim,
                num_rois=num_rois,
                dropout=positional_dropout,
                init_std=positional_init_std,
            )
        else:
            self.positional_encoding = GradientPositionalEncoding(
                dim, num_rois, num_gradients, positional_mode, positional_dropout
            )
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    dim=dim,
                    num_heads=num_heads,
                    mlp_dim=mlp_dim,
                    attention_dropout=attention_dropout,
                    projection_dropout=projection_dropout,
                    mlp_dropout=mlp_dropout,
                    qkv_bias=qkv_bias,
                    layer_norm_eps=layer_norm_eps,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(normalized_shape=dim, eps=layer_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        valid_roi_mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
        gradient_maps: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[list[torch.Tensor]], torch.Tensor]:
        if x.ndim != 3:
            raise ValueError(
                f"SpatialTransformer expects x with shape (B, R, T), but received {tuple(x.shape)}."
            )
        (batch_size, num_rois, time_steps) = x.shape
        if num_rois != self.num_rois:
            raise ValueError(
                f"Expected exactly {self.num_rois} ROIs, but received {num_rois}. This may indicate a parcellation or ROI-ordering mismatch."
            )
        if time_steps != self.time_steps:
            raise ValueError(
                f"Expected exactly {self.time_steps} time points, but received {time_steps}. This implementation uses a fixed time-series projection and therefore requires a fixed temporal window length."
            )
        if valid_roi_mask is not None:
            expected_shape = (batch_size, num_rois)
            if valid_roi_mask.shape != expected_shape:
                raise ValueError(
                    f"valid_roi_mask must have shape {expected_shape}, but received {tuple(valid_roi_mask.shape)}."
                )
            valid_roi_mask = valid_roi_mask.to(device=x.device, dtype=torch.bool)
            if not valid_roi_mask.any(dim=1).all():
                raise ValueError("Every sample must contain at least one valid ROI.")
            x = x * valid_roi_mask.unsqueeze(-1).to(dtype=x.dtype)
        signal = x
        x = self.input_projection(x)
        if isinstance(self.positional_encoding, GradientPositionalEncoding):
            x, spatial_pe = self.positional_encoding(
                x, signal, gradient_maps=gradient_maps
            )
        else:
            if gradient_maps is not None:
                raise ValueError(
                    "External gradient_maps require gradient or mixed spatial positions."
                )
            x, spatial_pe = self.positional_encoding(x)
        if valid_roi_mask is not None:
            x = x * valid_roi_mask.unsqueeze(-1).to(dtype=x.dtype)
        attention_weights_all = [] if return_attention else None
        for layer in self.layers:
            (x, attention_weights) = layer(
                x,
                valid_token_mask=valid_roi_mask,
                return_attention=return_attention,
                is_causal=False,
            )
            if return_attention:
                attention_weights_all.append(attention_weights)
        x = self.final_norm(x)
        if valid_roi_mask is not None:
            x = x * valid_roi_mask.unsqueeze(-1).to(dtype=x.dtype)
        return (x, attention_weights_all, spatial_pe)
