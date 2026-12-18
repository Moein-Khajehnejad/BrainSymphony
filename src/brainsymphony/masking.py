"""Visibility masks for temporal tokens, ROI tokens and signal entries."""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn


class TokenMasker1D(nn.Module):
    def __init__(
        self,
        mask_ratio: float = 0.15,
        ensure_at_least_one_masked: bool = True,
        ensure_at_least_one_visible: bool = True,
    ):
        super().__init__()
        if not 0.0 <= mask_ratio < 1.0:
            raise ValueError(
                f"mask_ratio must be in [0, 1), but received {mask_ratio}."
            )
        self.mask_ratio = float(mask_ratio)
        self.ensure_at_least_one_masked = ensure_at_least_one_masked
        self.ensure_at_least_one_visible = ensure_at_least_one_visible

    def forward(
        self,
        x: torch.Tensor,
        valid_time_mask: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(
                f"TokenMasker1D expects x with shape (B, R, T), but received {tuple(x.shape)}."
            )
        (batch_size, _, num_timepoints) = x.shape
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
        valid_counts = valid_time_mask.sum(dim=1)
        if (valid_counts == 0).any():
            raise ValueError("Every sample must contain at least one valid time point.")
        visible_time_mask = valid_time_mask.clone()
        if self.mask_ratio == 0.0:
            return visible_time_mask
        for batch_index in range(batch_size):
            valid_indices = torch.nonzero(
                valid_time_mask[batch_index], as_tuple=False
            ).squeeze(1)
            num_valid = int(valid_indices.numel())
            num_masked = int(round(self.mask_ratio * num_valid))
            if (
                self.ensure_at_least_one_masked
                and self.mask_ratio > 0.0
                and (num_valid > 1)
            ):
                num_masked = max(num_masked, 1)
            if self.ensure_at_least_one_visible:
                num_masked = min(num_masked, max(num_valid - 1, 0))
            else:
                num_masked = min(num_masked, num_valid)
            if num_masked == 0:
                continue
            permutation = torch.randperm(
                num_valid, device=x.device, generator=generator
            )
            hidden_indices = valid_indices[permutation[:num_masked]]
            visible_time_mask[batch_index, hidden_indices] = False
        return visible_time_mask


class TokenMasker2D(nn.Module):
    def __init__(
        self,
        mask_ratio: float = 0.15,
        ensure_at_least_one_masked: bool = True,
        ensure_at_least_one_visible: bool = True,
    ):
        super().__init__()
        if not 0.0 <= mask_ratio < 1.0:
            raise ValueError(
                f"mask_ratio must be in [0, 1), but received {mask_ratio}."
            )
        self.mask_ratio = float(mask_ratio)
        self.ensure_at_least_one_masked = bool(ensure_at_least_one_masked)
        self.ensure_at_least_one_visible = bool(ensure_at_least_one_visible)

    def forward(
        self,
        x: torch.Tensor,
        valid_roi_mask: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(
                f"TokenMasker2D expects x with shape (B, R, T), but received {tuple(x.shape)}."
            )
        (batch_size, num_rois, num_timepoints) = x.shape
        if num_rois == 0:
            raise ValueError("The input must contain at least one ROI.")
        if num_timepoints == 0:
            raise ValueError("The input must contain at least one time point.")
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
        valid_counts = valid_roi_mask.sum(dim=1)
        if (valid_counts == 0).any():
            raise ValueError("Every sample must contain at least one valid ROI.")
        visible_roi_mask = valid_roi_mask.clone()
        if self.mask_ratio == 0.0:
            return visible_roi_mask
        for batch_index in range(batch_size):
            valid_indices = torch.nonzero(
                valid_roi_mask[batch_index], as_tuple=False
            ).squeeze(1)
            num_valid = int(valid_indices.numel())
            num_masked = int(round(self.mask_ratio * num_valid))
            if (
                self.ensure_at_least_one_masked
                and self.mask_ratio > 0.0
                and (num_valid > 1)
            ):
                num_masked = max(num_masked, 1)
            if self.ensure_at_least_one_visible:
                num_masked = min(num_masked, max(num_valid - 1, 0))
            else:
                num_masked = min(num_masked, num_valid)
            if num_masked == 0:
                continue
            permutation = torch.randperm(
                num_valid, device=x.device, generator=generator
            )
            hidden_indices = valid_indices[permutation[:num_masked]]
            visible_roi_mask[batch_index, hidden_indices] = False
        return visible_roi_mask


class TimePointMasker(nn.Module):
    def __init__(
        self,
        mask_ratio: float = 0.15,
        ensure_at_least_one_masked: bool = True,
        ensure_at_least_one_visible: bool = True,
    ):
        super().__init__()
        if not 0.0 <= mask_ratio < 1.0:
            raise ValueError(
                f"mask_ratio must be in [0, 1), but received {mask_ratio}."
            )
        self.mask_ratio = float(mask_ratio)
        self.ensure_at_least_one_masked = bool(ensure_at_least_one_masked)
        self.ensure_at_least_one_visible = bool(ensure_at_least_one_visible)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(
                f"TimePointMasker expects x with shape (B, R, T), but received {tuple(x.shape)}."
            )
        (batch_size, num_rois, num_timepoints) = x.shape
        if num_rois == 0:
            raise ValueError("The input must contain at least one ROI.")
        if num_timepoints == 0:
            raise ValueError("The input must contain at least one time point.")
        if valid_mask is None:
            valid_mask = torch.ones(
                batch_size, num_rois, num_timepoints, dtype=torch.bool, device=x.device
            )
        else:
            if valid_mask.shape != x.shape:
                raise ValueError(
                    f"valid_mask must have the same shape as x: {tuple(x.shape)}, but received {tuple(valid_mask.shape)}."
                )
            valid_mask = valid_mask.to(device=x.device, dtype=torch.bool)
        valid_counts = valid_mask.sum(dim=-1)
        if (valid_counts == 0).any():
            raise ValueError(
                "Every ROI time series must contain at least one valid time point."
            )
        if self.mask_ratio == 0.0:
            return valid_mask.clone()
        num_masked = torch.round(valid_counts.float() * self.mask_ratio).long()
        if self.ensure_at_least_one_masked:
            can_mask = valid_counts > 1
            num_masked = torch.where(
                can_mask, num_masked.clamp_min(1), torch.zeros_like(num_masked)
            )
        if self.ensure_at_least_one_visible:
            num_masked = torch.minimum(num_masked, (valid_counts - 1).clamp_min(0))
        else:
            num_masked = torch.minimum(num_masked, valid_counts)
        random_scores = torch.rand(
            batch_size, num_rois, num_timepoints, device=x.device, generator=generator
        )
        random_scores = random_scores.masked_fill(~valid_mask, float("inf"))
        ordering = torch.argsort(random_scores, dim=-1)
        ranks = torch.empty_like(ordering)
        rank_values = torch.arange(num_timepoints, device=x.device).view(
            1, 1, num_timepoints
        )
        ranks.scatter_(dim=-1, index=ordering, src=rank_values.expand_as(ordering))
        hidden_mask = valid_mask & (ranks < num_masked.unsqueeze(-1))
        visible_mask = valid_mask & ~hidden_mask
        return visible_mask


class RandomTokenMasker(nn.Module):
    def __init__(
        self,
        mask_ratio: float = 0.5,
        ensure_at_least_one_masked: bool = True,
        ensure_at_least_one_visible: bool = True,
    ):
        super().__init__()
        if not 0.0 <= mask_ratio < 1.0:
            raise ValueError(
                f"mask_ratio must be in [0, 1), but received {mask_ratio}."
            )
        self.mask_ratio = float(mask_ratio)
        self.ensure_at_least_one_masked = bool(ensure_at_least_one_masked)
        self.ensure_at_least_one_visible = bool(ensure_at_least_one_visible)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(
                f"RandomTokenMasker expects x with shape (B, R, T), but received {tuple(x.shape)}."
            )
        (batch_size, num_rois, num_timepoints) = x.shape
        if num_rois == 0 or num_timepoints == 0:
            raise ValueError(
                "The input must contain at least one ROI and one time point."
            )
        if valid_mask is None:
            valid_mask = torch.ones_like(x, dtype=torch.bool)
        else:
            if valid_mask.shape != x.shape:
                raise ValueError(
                    f"valid_mask must have the same shape as x: {tuple(x.shape)}, but received {tuple(valid_mask.shape)}."
                )
            valid_mask = valid_mask.to(device=x.device, dtype=torch.bool)
        flat_valid = valid_mask.reshape(batch_size, num_rois * num_timepoints)
        valid_counts = flat_valid.sum(dim=1)
        if (valid_counts == 0).any():
            raise ValueError("Every sample must contain at least one valid value.")
        if self.mask_ratio == 0.0:
            return valid_mask.clone()
        num_masked = torch.round(valid_counts.float() * self.mask_ratio).long()
        if self.ensure_at_least_one_masked:
            can_mask = valid_counts > 1
            num_masked = torch.where(
                can_mask, num_masked.clamp_min(1), torch.zeros_like(num_masked)
            )
        if self.ensure_at_least_one_visible:
            num_masked = torch.minimum(num_masked, (valid_counts - 1).clamp_min(0))
        else:
            num_masked = torch.minimum(num_masked, valid_counts)
        num_tokens = num_rois * num_timepoints
        random_scores = torch.rand(
            batch_size, num_tokens, device=x.device, generator=generator
        )
        random_scores = random_scores.masked_fill(~flat_valid, float("inf"))
        ordering = torch.argsort(random_scores, dim=1)
        ranks = torch.empty_like(ordering)
        rank_values = (
            torch.arange(num_tokens, device=x.device)
            .unsqueeze(0)
            .expand(batch_size, num_tokens)
        )
        ranks.scatter_(dim=1, index=ordering, src=rank_values)
        flat_hidden = flat_valid & (ranks < num_masked.unsqueeze(1))
        flat_visible = flat_valid & ~flat_hidden
        return flat_visible.reshape(batch_size, num_rois, num_timepoints)
