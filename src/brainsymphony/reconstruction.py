"""Masked reconstruction objectives for temporal and spatial streams."""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from .masking import TokenMasker1D, TokenMasker2D


class MaskedTemporalTransformer(nn.Module):
    def __init__(
        self,
        temporal_transformer: nn.Module,
        masker: TokenMasker1D,
        decoder_hidden_dim: int = 256,
        decoder_dropout: float = 0.1,
        mask_token_init_std: float = 0.0,
    ):
        super().__init__()
        if decoder_hidden_dim <= 0:
            raise ValueError(
                f"decoder_hidden_dim must be positive, but received {decoder_hidden_dim}."
            )
        if not 0.0 <= decoder_dropout < 1.0:
            raise ValueError(
                f"decoder_dropout must be in [0, 1), but received {decoder_dropout}."
            )
        if mask_token_init_std < 0.0:
            raise ValueError(
                f"mask_token_init_std must be non-negative, but received {mask_token_init_std}."
            )
        required_attributes = ("num_rois", "dim")
        for attribute in required_attributes:
            if not hasattr(temporal_transformer, attribute):
                raise ValueError(
                    f"temporal_transformer must expose the attribute `{attribute}`."
                )
        self.temporal_transformer = temporal_transformer
        self.masker = masker
        self.num_rois = int(temporal_transformer.num_rois)
        self.latent_dim = int(temporal_transformer.dim)
        self.mask_token = nn.Parameter(torch.empty(1, 1, self.num_rois))
        if mask_token_init_std == 0.0:
            nn.init.zeros_(self.mask_token)
        else:
            nn.init.normal_(self.mask_token, mean=0.0, std=mask_token_init_std)
        self.decoder = nn.Sequential(
            nn.Linear(self.latent_dim, decoder_hidden_dim),
            nn.GELU(),
            nn.Dropout(decoder_dropout),
            nn.Linear(decoder_hidden_dim, self.num_rois),
        )

    def forward(
        self,
        x: torch.Tensor,
        valid_time_mask: Optional[torch.Tensor] = None,
        visible_time_mask: Optional[torch.Tensor] = None,
        mask_generator: Optional[torch.Generator] = None,
        return_attention: bool = False,
        position_offset: int = 0,
        compute_loss: bool = True,
    ) -> tuple[
        Optional[torch.Tensor],
        torch.Tensor,
        torch.Tensor,
        Optional[list[torch.Tensor]],
        torch.Tensor,
        torch.Tensor,
    ]:
        if x.ndim != 3:
            raise ValueError(
                f"MaskedTemporalTransformer expects x with shape (B, R, T), but received {tuple(x.shape)}."
            )
        (batch_size, num_rois, num_timepoints) = x.shape
        if num_rois != self.num_rois:
            raise ValueError(f"Expected {self.num_rois} ROIs, but received {num_rois}.")
        if num_timepoints == 0:
            raise ValueError("The input must contain at least one time point.")
        if valid_time_mask is None:
            valid_time_mask = torch.ones(
                batch_size, num_timepoints, dtype=torch.bool, device=x.device
            )
        else:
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
        if visible_time_mask is None:
            visible_time_mask = self.masker(
                x, valid_time_mask=valid_time_mask, generator=mask_generator
            )
        else:
            expected_shape = (batch_size, num_timepoints)
            if visible_time_mask.shape != expected_shape:
                raise ValueError(
                    f"visible_time_mask must have shape {expected_shape}, but received {tuple(visible_time_mask.shape)}."
                )
            visible_time_mask = visible_time_mask.to(device=x.device, dtype=torch.bool)
            if (visible_time_mask & ~valid_time_mask).any():
                raise ValueError(
                    "visible_time_mask marks one or more invalid/padded time points as visible."
                )
        hidden_time_mask = valid_time_mask & ~visible_time_mask
        temporal_tokens = x.transpose(1, 2)
        valid_expanded = valid_time_mask.unsqueeze(-1)
        hidden_expanded = hidden_time_mask.unsqueeze(-1)
        temporal_tokens = torch.where(
            valid_expanded, temporal_tokens, torch.zeros_like(temporal_tokens)
        )
        mask_token = self.mask_token.to(dtype=temporal_tokens.dtype)
        masked_temporal_tokens = torch.where(
            hidden_expanded,
            mask_token.expand(batch_size, num_timepoints, self.num_rois),
            temporal_tokens,
        )
        masked_x = masked_temporal_tokens.transpose(1, 2)
        (temporal_embeddings, attention_weights, temporal_positional_encoding) = (
            self.temporal_transformer(
                masked_x,
                valid_time_mask=valid_time_mask,
                return_attention=return_attention,
                position_offset=position_offset,
            )
        )
        reconstruction = self.decoder(temporal_embeddings)
        reconstruction = reconstruction.transpose(1, 2)
        reconstruction = reconstruction * valid_time_mask[:, None, :].to(
            dtype=reconstruction.dtype
        )
        loss = None
        if compute_loss:
            num_hidden_timepoints = hidden_time_mask.sum()
            if num_hidden_timepoints == 0:
                raise ValueError(
                    "compute_loss=True, but the batch contains no masked valid time points. Use a positive mask_ratio, supply a mask containing hidden positions, or set compute_loss=False for feature extraction."
                )
            squared_error = (reconstruction.float() - x.float()).square()
            hidden_weights = hidden_time_mask[:, None, :].to(dtype=squared_error.dtype)
            numerator = (squared_error * hidden_weights).sum()
            denominator = (num_hidden_timepoints * self.num_rois).to(
                dtype=squared_error.dtype
            )
            loss = numerator / denominator.clamp_min(1.0)
        return (
            loss,
            reconstruction,
            visible_time_mask,
            attention_weights,
            temporal_embeddings,
            temporal_positional_encoding,
        )


class MaskedSpatialTransformer(nn.Module):
    def __init__(
        self,
        spatial_transformer: nn.Module,
        masker: TokenMasker2D,
        decoder_hidden_dim: int = 256,
        decoder_dropout: float = 0.1,
        mask_token_init_std: float = 0.0,
    ):
        super().__init__()
        if decoder_hidden_dim <= 0:
            raise ValueError(
                f"decoder_hidden_dim must be positive, but received {decoder_hidden_dim}."
            )
        if not 0.0 <= decoder_dropout < 1.0:
            raise ValueError(
                f"decoder_dropout must be in [0, 1), but received {decoder_dropout}."
            )
        if mask_token_init_std < 0.0:
            raise ValueError(
                f"mask_token_init_std must be non-negative, but received {mask_token_init_std}."
            )
        required_attributes = ("num_rois", "time_steps", "dim")
        for attribute in required_attributes:
            if not hasattr(spatial_transformer, attribute):
                raise ValueError(
                    f"spatial_transformer must expose the attribute `{attribute}`."
                )
        self.spatial_transformer = spatial_transformer
        self.masker = masker
        self.num_rois = int(spatial_transformer.num_rois)
        self.time_steps = int(spatial_transformer.time_steps)
        self.latent_dim = int(spatial_transformer.dim)
        self.mask_token = nn.Parameter(torch.empty(1, 1, self.time_steps))
        if mask_token_init_std == 0.0:
            nn.init.zeros_(self.mask_token)
        else:
            nn.init.normal_(self.mask_token, mean=0.0, std=mask_token_init_std)
        self.decoder = nn.Sequential(
            nn.Linear(self.latent_dim, decoder_hidden_dim),
            nn.GELU(),
            nn.Dropout(decoder_dropout),
            nn.Linear(decoder_hidden_dim, self.time_steps),
        )

    def forward(
        self,
        x: torch.Tensor,
        valid_roi_mask: Optional[torch.Tensor] = None,
        visible_roi_mask: Optional[torch.Tensor] = None,
        mask_generator: Optional[torch.Generator] = None,
        return_attention: bool = False,
        compute_loss: bool = True,
    ) -> tuple[
        Optional[torch.Tensor],
        torch.Tensor,
        torch.Tensor,
        Optional[list[torch.Tensor]],
        torch.Tensor,
        torch.Tensor,
    ]:
        if x.ndim != 3:
            raise ValueError(
                f"MaskedSpatialTransformer expects x with shape (B, R, T), but received {tuple(x.shape)}."
            )
        (batch_size, num_rois, time_steps) = x.shape
        if num_rois != self.num_rois:
            raise ValueError(f"Expected {self.num_rois} ROIs, but received {num_rois}.")
        if time_steps != self.time_steps:
            raise ValueError(
                f"Expected {self.time_steps} time points, but received {time_steps}."
            )
        if valid_roi_mask is None:
            valid_roi_mask = torch.ones(
                batch_size, num_rois, dtype=torch.bool, device=x.device
            )
        else:
            expected_shape = (batch_size, num_rois)
            if valid_roi_mask.shape != expected_shape:
                raise ValueError(
                    f"valid_roi_mask must have shape {expected_shape}, but received {tuple(valid_roi_mask.shape)}."
                )
            valid_roi_mask = valid_roi_mask.to(device=x.device, dtype=torch.bool)
            if not valid_roi_mask.any(dim=1).all():
                raise ValueError("Every sample must contain at least one valid ROI.")
        if visible_roi_mask is None:
            visible_roi_mask = self.masker(
                x, valid_roi_mask=valid_roi_mask, generator=mask_generator
            )
        else:
            expected_shape = (batch_size, num_rois)
            if visible_roi_mask.shape != expected_shape:
                raise ValueError(
                    f"visible_roi_mask must have shape {expected_shape}, but received {tuple(visible_roi_mask.shape)}."
                )
            visible_roi_mask = visible_roi_mask.to(device=x.device, dtype=torch.bool)
            if (visible_roi_mask & ~valid_roi_mask).any():
                raise ValueError(
                    "visible_roi_mask marks one or more invalid ROIs as visible."
                )
        hidden_roi_mask = valid_roi_mask & ~visible_roi_mask
        valid_expanded = valid_roi_mask.unsqueeze(-1)
        hidden_expanded = hidden_roi_mask.unsqueeze(-1)
        clean_x = torch.where(valid_expanded, x, torch.zeros_like(x))
        mask_token = self.mask_token.to(dtype=x.dtype)
        masked_x = torch.where(
            hidden_expanded,
            mask_token.expand(batch_size, num_rois, self.time_steps),
            clean_x,
        )
        (spatial_embeddings, attention_weights, spatial_positional_encoding) = (
            self.spatial_transformer(
                masked_x,
                valid_roi_mask=valid_roi_mask,
                return_attention=return_attention,
            )
        )
        reconstruction = self.decoder(spatial_embeddings)
        reconstruction = reconstruction * valid_roi_mask.unsqueeze(-1).to(
            dtype=reconstruction.dtype
        )
        loss = None
        if compute_loss:
            num_hidden_rois = hidden_roi_mask.sum()
            if num_hidden_rois == 0:
                raise ValueError(
                    "compute_loss=True, but the batch contains no deliberately hidden valid ROIs. Use a positive mask_ratio, provide a mask with hidden ROIs, or set compute_loss=False for feature extraction."
                )
            squared_error = (reconstruction.float() - x.float()).square()
            hidden_weights = hidden_roi_mask.unsqueeze(-1).to(dtype=squared_error.dtype)
            numerator = (squared_error * hidden_weights).sum()
            denominator = (num_hidden_rois * self.time_steps).to(
                dtype=squared_error.dtype
            )
            loss = numerator / denominator.clamp_min(1.0)
        return (
            loss,
            reconstruction,
            visible_roi_mask,
            attention_weights,
            spatial_embeddings,
            spatial_positional_encoding,
        )
