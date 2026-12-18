"""Residual temporal convolutions shared across ROIs."""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from .masking import TimePointMasker


class ResidualTemporalConvBlock(nn.Module):
    def __init__(
        self, dim: int, kernel_size: int = 5, dilation: int = 1, dropout: float = 0.1
    ):
        super().__init__()
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer.")
        if dilation <= 0:
            raise ValueError("dilation must be positive.")
        padding = dilation * (kernel_size - 1) // 2
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.conv1 = nn.Conv1d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=padding,
        )
        self.conv2 = nn.Conv1d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=padding,
        )
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm1(x)
        x = x.transpose(1, 2)
        x = self.conv1(x)
        x = x.transpose(1, 2)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.norm2(x)
        x = x.transpose(1, 2)
        x = self.conv2(x)
        x = x.transpose(1, 2)
        x = self.dropout(x)
        return residual + x


class MaskedConv1DTemporalModel(nn.Module):
    def __init__(
        self,
        masker: Optional[TimePointMasker] = None,
        signal_dim: int = 64,
        kernel_size: int = 5,
        num_conv_blocks: int = 2,
        dilation_growth: int = 2,
        conv_dropout: float = 0.1,
        decoder_hidden_dims: tuple[int, ...] = (32, 8),
        decoder_dropout: float = 0.1,
        mask_token_init_std: float = 0.0,
        decode_chunk_size: Optional[int] = 200000,
    ):
        super().__init__()
        if signal_dim <= 0:
            raise ValueError(f"signal_dim must be positive, received {signal_dim}.")
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer.")
        if num_conv_blocks < 0:
            raise ValueError("num_conv_blocks must be non-negative.")
        if dilation_growth <= 0:
            raise ValueError("dilation_growth must be positive.")
        if not 0.0 <= conv_dropout < 1.0:
            raise ValueError("conv_dropout must be in [0, 1).")
        if not 0.0 <= decoder_dropout < 1.0:
            raise ValueError("decoder_dropout must be in [0, 1).")
        if mask_token_init_std < 0.0:
            raise ValueError("mask_token_init_std must be non-negative.")
        if decode_chunk_size is not None and decode_chunk_size <= 0:
            raise ValueError("decode_chunk_size must be positive or None.")
        self.masker = masker
        self.signal_dim = signal_dim
        self.decode_chunk_size = decode_chunk_size
        self.mask_token = nn.Parameter(torch.empty(1, 1, 1))
        if mask_token_init_std == 0.0:
            nn.init.zeros_(self.mask_token)
        else:
            nn.init.normal_(self.mask_token, mean=0.0, std=mask_token_init_std)
        initial_padding = (kernel_size - 1) // 2
        self.input_conv = nn.Conv1d(
            in_channels=1,
            out_channels=signal_dim,
            kernel_size=kernel_size,
            padding=initial_padding,
        )
        self.input_activation = nn.GELU()
        self.input_norm = nn.LayerNorm(signal_dim)
        self.conv_blocks = nn.ModuleList(
            [
                ResidualTemporalConvBlock(
                    dim=signal_dim,
                    kernel_size=kernel_size,
                    dilation=dilation_growth**block_index,
                    dropout=conv_dropout,
                )
                for block_index in range(num_conv_blocks)
            ]
        )
        self.final_norm = nn.LayerNorm(signal_dim)
        decoder_layers = []
        previous_dim = signal_dim
        for hidden_dim in decoder_hidden_dims:
            if hidden_dim <= 0:
                raise ValueError("All decoder hidden dimensions must be positive.")
            decoder_layers.extend(
                [
                    nn.Linear(previous_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(decoder_dropout),
                ]
            )
            previous_dim = hidden_dim
        decoder_layers.append(nn.Linear(previous_dim, 1))
        self.decoder = nn.Sequential(*decoder_layers)

    def _decode_features(self, features: torch.Tensor) -> torch.Tensor:
        if self.decode_chunk_size is None:
            return self.decoder(features)
        outputs = []
        for start in range(0, features.shape[0], self.decode_chunk_size):
            end = start + self.decode_chunk_size
            outputs.append(self.decoder(features[start:end]))
        return torch.cat(outputs, dim=0)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        visible_mask: Optional[torch.Tensor] = None,
        mask_generator: Optional[torch.Generator] = None,
        compute_reconstruction: bool = True,
        compute_loss: bool = True,
    ) -> tuple[
        Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor, torch.Tensor
    ]:
        if x.ndim != 3:
            raise ValueError(
                f"MaskedConv1DTemporalModel expects x with shape (B, R, T), but received {tuple(x.shape)}."
            )
        (batch_size, num_rois, num_timepoints) = x.shape
        if num_rois == 0 or num_timepoints == 0:
            raise ValueError(
                "The input must contain at least one ROI and one time point."
            )
        if compute_loss and (not compute_reconstruction):
            raise ValueError("compute_loss=True requires compute_reconstruction=True.")
        if valid_mask is None:
            valid_mask = torch.ones_like(x, dtype=torch.bool)
        else:
            if valid_mask.shape != x.shape:
                raise ValueError("valid_mask must have the same shape as x.")
            valid_mask = valid_mask.to(device=x.device, dtype=torch.bool)
        if not valid_mask.any(dim=-1).all():
            raise ValueError("Every ROI must contain at least one valid time point.")
        if visible_mask is None:
            if self.masker is None:
                visible_mask = valid_mask.clone()
            else:
                visible_mask = self.masker(
                    x, valid_mask=valid_mask, generator=mask_generator
                )
        else:
            if visible_mask.shape != x.shape:
                raise ValueError("visible_mask must have the same shape as x.")
            visible_mask = visible_mask.to(device=x.device, dtype=torch.bool)
            if (visible_mask & ~valid_mask).any():
                raise ValueError("visible_mask marks invalid positions as visible.")
        hidden_mask = valid_mask & ~visible_mask
        clean_x = torch.where(valid_mask, x, torch.zeros_like(x))
        mask_token = self.mask_token.to(dtype=x.dtype)
        masked_x = torch.where(hidden_mask, mask_token.expand_as(x), clean_x)
        flattened_x = masked_x.reshape(batch_size * num_rois, 1, num_timepoints)
        features = self.input_conv(flattened_x)
        features = features.transpose(1, 2)
        features = self.input_activation(features)
        features = self.input_norm(features)
        for block in self.conv_blocks:
            features = block(features)
        features = self.final_norm(features)
        flattened_valid_mask = valid_mask.reshape(batch_size * num_rois, num_timepoints)
        features = features * flattened_valid_mask.unsqueeze(-1).to(
            dtype=features.dtype
        )
        local_features = features.reshape(
            batch_size, num_rois, num_timepoints, self.signal_dim
        )
        reconstruction = None
        if compute_reconstruction:
            flattened_features = features.reshape(
                batch_size * num_rois * num_timepoints, self.signal_dim
            )
            decoded = self._decode_features(flattened_features)
            reconstruction = decoded.reshape(batch_size, num_rois, num_timepoints)
            reconstruction = reconstruction * valid_mask.to(dtype=reconstruction.dtype)
        loss = None
        if compute_loss:
            num_hidden_values = hidden_mask.sum()
            if num_hidden_values == 0:
                raise ValueError(
                    "compute_loss=True, but there are no deliberately hidden valid values. Use a positive mask ratio, supply a mask containing hidden values, or set compute_loss=False."
                )
            squared_error = (reconstruction.float() - x.float()).square()
            hidden_weights = hidden_mask.to(dtype=squared_error.dtype)
            loss = (squared_error * hidden_weights).sum() / num_hidden_values.to(
                dtype=squared_error.dtype
            ).clamp_min(1.0)
        return (loss, reconstruction, visible_mask, local_features)
