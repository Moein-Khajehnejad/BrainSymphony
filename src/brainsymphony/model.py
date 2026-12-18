"""Composable functional, structural and multimodal representations."""

from __future__ import annotations

from copy import deepcopy

import torch
import torch.nn.functional as F
from torch import nn

from .context import MaskedConv1DTemporalModel
from .encoders import SpatialTransformer, TemporalTransformer
from .masking import RandomTokenMasker, TimePointMasker, TokenMasker1D, TokenMasker2D
from .perceiver import PerceiverIOModelROIWise
from .reconstruction import MaskedSpatialTransformer, MaskedTemporalTransformer
from .structural import StructuralEncoder


def _initialize_functional(module):
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Conv1d):
        nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class AdaptiveFusion(nn.Module):
    """Scalar-per-ROI gating of functional and structural tokens."""

    def __init__(self, functional_dim, structural_dim, output_dim):
        super().__init__()
        self.functional = nn.Linear(functional_dim, output_dim)
        self.structural = nn.Linear(structural_dim, output_dim)
        self.gate = nn.Linear(2 * output_dim, 1)

    def forward(self, functional, structural):
        functional = self.functional(functional)
        structural = self.structural(structural)
        gates = torch.sigmoid(self.gate(torch.cat([functional, structural], -1)))
        return (gates * functional + (1 - gates) * structural, gates)


class BrainSymphony(nn.Module):
    """Build a model from an architecture dictionary.

    Inputs are finite, already prepared tensors. Their preparation and
    iteration belong to the calling application.
    """

    def __init__(self, config):
        super().__init__()
        self.config = deepcopy(config)
        (regions, time) = (config["num_rois"], config["time_steps"])
        if not config.get("fmri") and (not config.get("structural")):
            raise ValueError("Enable at least one modality.")
        if config.get("fmri"):
            self.temporal = MaskedTemporalTransformer(
                TemporalTransformer(num_rois=regions, **config["temporal"]),
                TokenMasker1D(mask_ratio=0.5),
                **config["temporal_decoder"],
            )
            self.spatial = MaskedSpatialTransformer(
                SpatialTransformer(
                    num_rois=regions, time_steps=time, **config["spatial"]
                ),
                TokenMasker2D(mask_ratio=0.5),
                **config["spatial_decoder"],
            )
            self.context = MaskedConv1DTemporalModel(
                masker=TimePointMasker(mask_ratio=0.5), **config["context"]
            )
            self.perceiver = PerceiverIOModelROIWise(
                roi_dim=config["spatial"]["dim"],
                time_dim=config["temporal"]["dim"],
                signal_dim=config["context"]["signal_dim"],
                num_rois=regions,
                time_steps=time,
                **config["perceiver"],
            )
            for module in (self.temporal, self.spatial, self.context, self.perceiver):
                module.apply(_initialize_functional)
        if config.get("structural"):
            self.graph = StructuralEncoder(num_rois=regions, **config["graph"])
        if (
            config.get("fmri")
            and config.get("structural")
            and config.get("fusion_enabled", True)
        ):
            self.fusion = AdaptiveFusion(
                config["perceiver"]["latent_dim"],
                config["graph"]["dim"],
                config.get("fusion_dim", 128),
            )

    def functional(
        self,
        fmri,
        visible=None,
        reconstruct=True,
        return_attention=False,
        gradient_maps=None,
    ):
        if visible is not None and gradient_maps is not None:
            raise ValueError(
                "External gradient_maps are for unmasked inference. Masked reconstruction computes gradients from observed values."
            )
        expected = (self.config["num_rois"], self.config["time_steps"])
        if (
            fmri.ndim != 3
            or fmri.shape[1:] != expected
            or (not torch.isfinite(fmri).all())
        ):
            raise ValueError(
                f"fMRI must be finite and have shape (B, {expected[0]}, {expected[1]})."
            )
        if visible is None:
            visible = torch.ones_like(fmri, dtype=torch.bool)
        if visible.shape != fmri.shape:
            raise ValueError("fMRI visibility must match the input shape.")
        visible = visible.to(device=fmri.device, dtype=torch.bool)
        observed = torch.where(visible, fmri, torch.zeros_like(fmri))
        (time, _, _) = self.temporal.temporal_transformer(
            observed, return_attention=False
        )
        (roi, _, _) = self.spatial.spatial_transformer(
            observed, return_attention=False, gradient_maps=gradient_maps
        )
        (_, _, _, context) = self.context(
            fmri, visible_mask=visible, compute_reconstruction=False, compute_loss=False
        )
        (reconstruction, tokens, attention) = self.perceiver(
            roi,
            time,
            context,
            return_cross_attention=return_attention,
            return_roi_attention=return_attention,
            compute_reconstruction=reconstruct,
        )
        return {
            "tokens": tokens,
            "reconstruction": reconstruction,
            "attention": attention,
        }

    def forward(
        self,
        fmri=None,
        adjacency=None,
        reconstruct=True,
        return_attention=False,
        gradient_maps=None,
    ):
        if gradient_maps is not None and fmri is None:
            raise ValueError("gradient_maps require an fMRI input.")
        outputs = {}
        if fmri is not None:
            if not self.config.get("fmri"):
                raise ValueError("This model has no functional branch.")
            outputs["fmri"] = self.functional(
                fmri,
                reconstruct=reconstruct,
                return_attention=return_attention,
                gradient_maps=gradient_maps,
            )
        if adjacency is not None:
            if not self.config.get("structural"):
                raise ValueError("This model has no structural branch.")
            outputs["structural"] = self.graph(
                adjacency, reconstruct=reconstruct, return_attention=return_attention
            )
        if not outputs:
            raise ValueError("Supply fmri, adjacency, or both.")
        if len(outputs) == 2:
            if not hasattr(self, "fusion"):
                raise ValueError(
                    "This checkpoint has independent modality branches. Apply each branch separately, or train a fusion gate before paired inference."
                )
            (functional, structural) = (
                outputs["fmri"]["tokens"],
                outputs["structural"]["tokens"],
            )
            if functional.shape[:2] != structural.shape[:2]:
                raise ValueError("Modalities must have matching batch and ROI axes.")
            (tokens, gates) = self.fusion(functional, structural)
            outputs["gates"] = gates
        else:
            tokens = next(iter(outputs.values()))["tokens"]
        outputs["roi_embeddings"] = tokens
        outputs["embedding"] = tokens.mean(1)
        return outputs

    def pretraining_loss(self, batch, stage, mask_ratio=None):
        if "gradient_maps" in batch:
            raise ValueError(
                "Omit external gradient_maps during masked pretraining; coordinates are computed from observed inputs."
            )
        if mask_ratio is None:
            mask_ratio = 0.2 if stage == "structural" else 0.5
        if not 0 < mask_ratio < 1:
            raise ValueError("mask_ratio must lie strictly between zero and one.")
        if stage == "structural":
            adjacency = batch["adjacency"]
            visible = self.graph.sample_visibility(adjacency, mask_ratio)
            return self.graph.reconstruction_loss(adjacency, visible)
        fmri = batch["fmri"]
        if stage == "temporal":
            self.temporal.masker.mask_ratio = mask_ratio
            return self.temporal(fmri)[0]
        if stage == "spatial":
            self.spatial.masker.mask_ratio = mask_ratio
            return self.spatial(fmri)[0]
        if stage == "context":
            self.context.masker.mask_ratio = mask_ratio
            return self.context(fmri)[0]
        if stage == "perceiver":
            visible = RandomTokenMasker(mask_ratio=mask_ratio)(fmri)
            output = self.functional(fmri, visible=visible)
            return F.mse_loss(output["reconstruction"][~visible], fmri[~visible])
        raise ValueError("Unknown pretraining stage.")
