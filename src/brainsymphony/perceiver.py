"""ROI-wise temporal cross-attention and whole-brain latent integration."""

from __future__ import annotations

import math
from typing import Any, Optional

import torch
from torch import nn

from .attention import TransformerBlock


class PerceiverIOModelROIWise(nn.Module):
    def __init__(
        self,
        roi_dim: int,
        time_dim: int,
        signal_dim: int,
        num_rois: int = 450,
        time_steps: int = 200,
        fmri_token_dim: int = 64,
        latent_dim: int = 128,
        num_heads: int = 4,
        num_transformer_blocks: int = 2,
        token_dropout: float = 0.1,
        cross_attention_dropout: float = 0.1,
        cross_projection_dropout: float = 0.1,
        latent_attention_dropout: float = 0.1,
        latent_projection_dropout: float = 0.1,
        latent_mlp_dropout: float = 0.1,
        decoder_hidden_dim: int = 256,
        decoder_dropout: float = 0.1,
        qkv_bias: bool = True,
        layer_norm_eps: float = 1e-05,
    ):
        super().__init__()
        positive_parameters = {
            "roi_dim": roi_dim,
            "time_dim": time_dim,
            "signal_dim": signal_dim,
            "num_rois": num_rois,
            "time_steps": time_steps,
            "fmri_token_dim": fmri_token_dim,
            "latent_dim": latent_dim,
            "num_heads": num_heads,
            "decoder_hidden_dim": decoder_hidden_dim,
        }
        for name, value in positive_parameters.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive, but received {value}.")
        if num_transformer_blocks < 0:
            raise ValueError(
                f"num_transformer_blocks must be non-negative, but received {num_transformer_blocks}."
            )
        if latent_dim % num_heads != 0:
            raise ValueError(
                f"latent_dim ({latent_dim}) must be divisible by num_heads ({num_heads})."
            )
        dropout_parameters = {
            "token_dropout": token_dropout,
            "cross_attention_dropout": cross_attention_dropout,
            "cross_projection_dropout": cross_projection_dropout,
            "latent_attention_dropout": latent_attention_dropout,
            "latent_projection_dropout": latent_projection_dropout,
            "latent_mlp_dropout": latent_mlp_dropout,
            "decoder_dropout": decoder_dropout,
        }
        for name, probability in dropout_parameters.items():
            if not 0.0 <= probability < 1.0:
                raise ValueError(
                    f"{name} must be in [0, 1), but received {probability}."
                )
        if layer_norm_eps <= 0.0:
            raise ValueError("layer_norm_eps must be positive.")
        self.roi_dim = int(roi_dim)
        self.time_dim = int(time_dim)
        self.signal_dim = int(signal_dim)
        self.num_rois = int(num_rois)
        self.time_steps = int(time_steps)
        self.fmri_token_dim = int(fmri_token_dim)
        self.latent_dim = int(latent_dim)
        self.num_heads = int(num_heads)
        self.roi_projection = nn.Sequential(
            nn.LayerNorm(roi_dim, eps=layer_norm_eps),
            nn.Linear(roi_dim, fmri_token_dim),
        )
        self.time_projection = nn.Sequential(
            nn.LayerNorm(time_dim, eps=layer_norm_eps),
            nn.Linear(time_dim, fmri_token_dim),
        )
        self.signal_projection = nn.Sequential(
            nn.LayerNorm(signal_dim, eps=layer_norm_eps),
            nn.Linear(signal_dim, fmri_token_dim),
        )
        self.fmri_token_norm = nn.LayerNorm(fmri_token_dim, eps=layer_norm_eps)
        self.fmri_token_mlp = nn.Sequential(
            nn.Linear(fmri_token_dim, 2 * fmri_token_dim),
            nn.GELU(),
            nn.Dropout(token_dropout),
            nn.Linear(2 * fmri_token_dim, fmri_token_dim),
            nn.Dropout(token_dropout),
        )
        self.fmri_token_final_norm = nn.LayerNorm(fmri_token_dim, eps=layer_norm_eps)
        self.learned_roi_queries = nn.Parameter(torch.empty(1, num_rois, latent_dim))
        nn.init.trunc_normal_(self.learned_roi_queries, mean=0.0, std=0.02)
        self.query_norm = nn.LayerNorm(latent_dim, eps=layer_norm_eps)
        self.roi_cross_attention = nn.MultiheadAttention(
            embed_dim=latent_dim,
            num_heads=num_heads,
            dropout=cross_attention_dropout,
            bias=True,
            kdim=fmri_token_dim,
            vdim=fmri_token_dim,
            batch_first=True,
        )
        self.cross_output_dropout = nn.Dropout(cross_projection_dropout)
        self.cross_output_norm = nn.LayerNorm(latent_dim, eps=layer_norm_eps)
        self.roi_transformer_blocks = nn.ModuleList(
            [
                TransformerBlock(
                    dim=latent_dim,
                    num_heads=num_heads,
                    mlp_dim=4 * latent_dim,
                    attention_dropout=latent_attention_dropout,
                    projection_dropout=latent_projection_dropout,
                    mlp_dropout=latent_mlp_dropout,
                    qkv_bias=qkv_bias,
                    layer_norm_eps=layer_norm_eps,
                )
                for _ in range(num_transformer_blocks)
            ]
        )
        self.final_roi_token_norm = nn.LayerNorm(latent_dim, eps=layer_norm_eps)
        self.decoder = nn.Sequential(
            nn.LayerNorm(latent_dim, eps=layer_norm_eps),
            nn.Linear(latent_dim, decoder_hidden_dim),
            nn.GELU(),
            nn.Dropout(decoder_dropout),
            nn.Linear(decoder_hidden_dim, time_steps),
        )

    def forward(
        self,
        roi_embeds: torch.Tensor,
        time_embeds: torch.Tensor,
        context_features: torch.Tensor,
        valid_roi_mask: Optional[torch.Tensor] = None,
        valid_time_mask: Optional[torch.Tensor] = None,
        valid_fmri_token_mask: Optional[torch.Tensor] = None,
        return_cross_attention: bool = False,
        return_roi_attention: bool = False,
        compute_reconstruction: bool = True,
    ) -> tuple[Optional[torch.Tensor], torch.Tensor, dict[str, Any]]:
        if roi_embeds.ndim != 3:
            raise ValueError(
                f"roi_embeds must have shape (B, R, roi_dim), but received {tuple(roi_embeds.shape)}."
            )
        if time_embeds.ndim != 3:
            raise ValueError(
                f"time_embeds must have shape (B, T, time_dim), but received {tuple(time_embeds.shape)}."
            )
        if context_features.ndim != 4:
            raise ValueError(
                f"context_features must have shape (B, R, T, signal_dim), but received {tuple(context_features.shape)}."
            )
        (batch_size, num_rois, roi_dim) = roi_embeds.shape
        (time_batch_size, num_timepoints, time_dim) = time_embeds.shape
        (context_batch_size, context_num_rois, context_num_timepoints, signal_dim) = (
            context_features.shape
        )
        if not batch_size == time_batch_size == context_batch_size:
            raise ValueError(
                "All three fMRI feature branches must have the same batch size."
            )
        if num_rois != self.num_rois:
            raise ValueError(f"Expected {self.num_rois} ROIs, but received {num_rois}.")
        if num_timepoints != self.time_steps:
            raise ValueError(
                f"Expected {self.time_steps} time points, but received {num_timepoints}."
            )
        if context_num_rois != num_rois:
            raise ValueError(
                "context_features and roi_embeds have different numbers of ROIs."
            )
        if context_num_timepoints != num_timepoints:
            raise ValueError(
                "context_features and time_embeds have different numbers of time points."
            )
        if roi_dim != self.roi_dim:
            raise ValueError(
                f"Expected roi_dim={self.roi_dim}, but received {roi_dim}."
            )
        if time_dim != self.time_dim:
            raise ValueError(
                f"Expected time_dim={self.time_dim}, but received {time_dim}."
            )
        if signal_dim != self.signal_dim:
            raise ValueError(
                f"Expected signal_dim={self.signal_dim}, but received {signal_dim}."
            )
        model_device = roi_embeds.device
        if time_embeds.device != model_device:
            raise ValueError("time_embeds and roi_embeds must be on the same device.")
        if context_features.device != model_device:
            raise ValueError(
                "context_features and roi_embeds must be on the same device."
            )
        if valid_roi_mask is None:
            valid_roi_mask = torch.ones(
                batch_size, num_rois, dtype=torch.bool, device=model_device
            )
        else:
            expected_shape = (batch_size, num_rois)
            if valid_roi_mask.shape != expected_shape:
                raise ValueError(
                    f"valid_roi_mask must have shape {expected_shape}, but received {tuple(valid_roi_mask.shape)}."
                )
            valid_roi_mask = valid_roi_mask.to(device=model_device, dtype=torch.bool)
        if valid_time_mask is None:
            valid_time_mask = torch.ones(
                batch_size, num_timepoints, dtype=torch.bool, device=model_device
            )
        else:
            expected_shape = (batch_size, num_timepoints)
            if valid_time_mask.shape != expected_shape:
                raise ValueError(
                    f"valid_time_mask must have shape {expected_shape}, but received {tuple(valid_time_mask.shape)}."
                )
            valid_time_mask = valid_time_mask.to(device=model_device, dtype=torch.bool)
        if not valid_roi_mask.any(dim=1).all():
            raise ValueError("Every sample must contain at least one valid ROI.")
        if not valid_time_mask.any(dim=1).all():
            raise ValueError("Every sample must contain at least one valid time point.")
        base_fmri_validity = valid_roi_mask.unsqueeze(-1) & valid_time_mask.unsqueeze(1)
        if valid_fmri_token_mask is None:
            valid_fmri_token_mask = base_fmri_validity
        else:
            expected_shape = (batch_size, num_rois, num_timepoints)
            if valid_fmri_token_mask.shape != expected_shape:
                raise ValueError(
                    f"valid_fmri_token_mask must have shape {expected_shape}, but received {tuple(valid_fmri_token_mask.shape)}."
                )
            valid_fmri_token_mask = valid_fmri_token_mask.to(
                device=model_device, dtype=torch.bool
            )
            if (valid_fmri_token_mask & ~base_fmri_validity).any():
                raise ValueError(
                    "valid_fmri_token_mask marks a token valid where its ROI or time point is invalid."
                )
        roi_component = self.roi_projection(roi_embeds)
        time_component = self.time_projection(time_embeds)
        signal_component = self.signal_projection(context_features)
        fmri_tokens = (
            roi_component.unsqueeze(2) + time_component.unsqueeze(1) + signal_component
        ) / math.sqrt(3.0)
        fmri_tokens = self.fmri_token_norm(fmri_tokens)
        fmri_tokens = fmri_tokens + self.fmri_token_mlp(fmri_tokens)
        fmri_tokens = self.fmri_token_final_norm(fmri_tokens)
        fmri_tokens = fmri_tokens * valid_fmri_token_mask.unsqueeze(-1).to(
            dtype=fmri_tokens.dtype
        )
        roi_queries = self.learned_roi_queries.expand(batch_size, -1, -1)
        roi_queries = self.query_norm(roi_queries)
        roi_queries = roi_queries * valid_roi_mask.unsqueeze(-1).to(
            dtype=roi_queries.dtype
        )
        local_queries = roi_queries.reshape(batch_size * num_rois, 1, self.latent_dim)
        local_fmri_tokens = fmri_tokens.reshape(
            batch_size * num_rois, num_timepoints, self.fmri_token_dim
        )
        local_token_mask = valid_fmri_token_mask.reshape(
            batch_size * num_rois, num_timepoints
        )
        safe_local_token_mask = local_token_mask.clone()
        rows_without_valid_tokens = ~safe_local_token_mask.any(dim=1)
        if rows_without_valid_tokens.any():
            safe_local_token_mask[rows_without_valid_tokens, 0] = True
        key_padding_mask = ~safe_local_token_mask
        (cross_attention_output, cross_attention_weights) = self.roi_cross_attention(
            query=local_queries,
            key=local_fmri_tokens,
            value=local_fmri_tokens,
            key_padding_mask=key_padding_mask,
            need_weights=return_cross_attention,
            average_attn_weights=False,
        )
        local_roi_tokens = self.cross_output_norm(
            local_queries + self.cross_output_dropout(cross_attention_output)
        )
        local_roi_tokens = local_roi_tokens.reshape(
            batch_size, num_rois, self.latent_dim
        )
        local_roi_tokens = local_roi_tokens * valid_roi_mask.unsqueeze(-1).to(
            dtype=local_roi_tokens.dtype
        )
        if return_cross_attention:
            cross_attention_weights = cross_attention_weights.squeeze(2).reshape(
                batch_size, num_rois, self.num_heads, num_timepoints
            )
            cross_attention_weights = cross_attention_weights * valid_roi_mask[
                :, :, None, None
            ].to(dtype=cross_attention_weights.dtype)
        else:
            cross_attention_weights = None
        roi_tokens = local_roi_tokens
        roi_attention_weights = [] if return_roi_attention else None
        for block in self.roi_transformer_blocks:
            (roi_tokens, block_attention) = block(
                roi_tokens,
                valid_token_mask=valid_roi_mask,
                return_attention=return_roi_attention,
                is_causal=False,
            )
            if return_roi_attention:
                roi_attention_weights.append(block_attention)
        roi_tokens = self.final_roi_token_norm(roi_tokens)
        roi_tokens = roi_tokens * valid_roi_mask.unsqueeze(-1).to(
            dtype=roi_tokens.dtype
        )
        reconstruction = None
        if compute_reconstruction:
            reconstruction = self.decoder(roi_tokens)
            valid_output_mask = valid_roi_mask.unsqueeze(
                -1
            ) & valid_time_mask.unsqueeze(1)
            reconstruction = reconstruction * valid_output_mask.to(
                dtype=reconstruction.dtype
            )
        auxiliary_outputs = {
            "local_roi_tokens": local_roi_tokens,
            "cross_attention": cross_attention_weights,
            "roi_self_attention": roi_attention_weights,
        }
        return (reconstruction, roi_tokens, auxiliary_outputs)
