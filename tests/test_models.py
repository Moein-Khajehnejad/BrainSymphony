from pathlib import Path

import pytest
import torch

from brainsymphony import (
    BrainSymphony,
    StructuralEncoder,
    default_config,
    load_checkpoint,
    save_checkpoint,
)
from brainsymphony.positions import functional_gradients

torch.set_num_threads(1)


def small_config(mode="learnable", modality="fmri"):
    cfg = default_config(6, 8, mode, modality)
    if cfg["fmri"]:
        for key in ["temporal", "spatial"]:
            cfg[key].update(dim=8, num_layers=1, num_heads=2, mlp_dim=16)
        cfg["spatial"]["num_gradients"] = 2
        cfg["context"].update(signal_dim=4, num_conv_blocks=1, decoder_hidden_dims=[4])
        cfg["perceiver"].update(
            fmri_token_dim=4, latent_dim=8, num_heads=2, num_transformer_blocks=1
        )
    if cfg["structural"]:
        cfg["graph"].update(dim=8, num_layers=1, num_heads=2, dropout=0.0)
    if modality == "multimodal":
        cfg["fusion_dim"] = 8
    return cfg


def graph_input(batch=2):
    adjacency = torch.randn(batch, 6, 6)
    return (adjacency + adjacency.transpose(-1, -2)) / 2


@pytest.mark.parametrize("mode", ["learnable", "gradient", "mixed"])
def test_functional_stages_and_roundtrip(mode, tmp_path):
    model = BrainSymphony(small_config(mode))
    batch = {"fmri": torch.randn(2, 6, 8)}
    for stage in ["temporal", "spatial", "context", "perceiver"]:
        model.zero_grad(set_to_none=True)
        loss = model.pretraining_loss(batch, stage)
        assert torch.isfinite(loss)
        loss.backward()
        parameters = getattr(model, stage).parameters()
        assert any((p.grad is not None and p.grad.abs().sum() > 0 for p in parameters))
    model.eval()
    expected = model(**batch)["roi_embeddings"]
    path = tmp_path / "model.pt"
    save_checkpoint(model, path)
    actual = load_checkpoint(path)(**batch)["roi_embeddings"]
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("attention_type", ["first_hop", "multi_hop", "diffusion"])
def test_graph_hidden_values_do_not_change_outputs(directed, attention_type):
    model = StructuralEncoder(
        6,
        dim=8,
        num_layers=2,
        num_heads=2,
        dropout=0,
        directed=directed,
        attention_type=attention_type,
    ).eval()
    adjacency = graph_input()
    visible = model.sample_visibility(adjacency, 0.5)
    altered = adjacency.clone()
    altered[~visible] = 250
    original = model(adjacency, visible)
    changed = model(altered, visible)
    torch.testing.assert_close(original["tokens"], changed["tokens"])
    torch.testing.assert_close(original["reconstruction"], changed["reconstruction"])
    target_input = adjacency.clone().requires_grad_()
    model(target_input, visible)["reconstruction"].sum().backward()
    assert torch.count_nonzero(target_input.grad[~visible]) == 0
    loss = model.reconstruction_loss(adjacency, visible)
    loss.backward()
    assert model.input_projection.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("mode", ["learnable", "gradient", "mixed"])
def test_functional_hidden_values_do_not_change_outputs(mode):
    model = BrainSymphony(small_config(mode)).eval()
    signal = torch.randn(2, 6, 8)
    visible = torch.rand_like(signal) > 0.5
    altered = torch.where(visible, signal, signal + 100)
    torch.testing.assert_close(
        model.functional(signal, visible)["tokens"],
        model.functional(altered, visible)["tokens"],
    )


def test_gradient_alignment_is_deterministic():
    signal = torch.randn(2, 6, 8)
    first = functional_gradients(signal, 2)
    second = functional_gradients(signal, 2)
    torch.testing.assert_close(first, second)
    torch.testing.assert_close(
        first.transpose(-1, -2) @ first,
        torch.eye(2).expand(2, -1, -1),
        atol=1e-05,
        rtol=1e-05,
    )


def test_version_zero():
    root = Path(__file__).resolve().parents[1]
    model = load_checkpoint(root / "checkpoints/v0/brainsymphony.pt")
    assert model.config["spatial"]["positional_mode"] == "learnable"
    (regions, time) = (model.config["num_rois"], model.config["time_steps"])
    with torch.inference_mode():
        result = model(fmri=torch.randn(1, regions, time), return_attention=True)
    assert result["roi_embeddings"].shape == (1, regions, 128)
    assert torch.isfinite(result["fmri"]["reconstruction"]).all()
    assert result["fmri"]["attention"]["roi_self_attention"][0].shape[-2:] == (
        regions,
        regions,
    )


def test_version_zero_metadata():
    root = Path(__file__).resolve().parents[1]
    payload = torch.load(root / "checkpoints/v0/brainsymphony.pt", weights_only=True)
    assert set(payload) == {
        "format_version",
        "model_version",
        "architecture",
        "state_dict",
    }
    assert all((torch.is_tensor(value) for value in payload["state_dict"].values()))


def test_scalar_gate_shared_across_features():
    from brainsymphony import AdaptiveFusion

    fusion = AdaptiveFusion(3, 3, 3)
    with torch.no_grad():
        for projection in (fusion.functional, fusion.structural):
            projection.weight.copy_(torch.eye(3))
            projection.bias.zero_()
        fusion.gate.weight.zero_()
        fusion.gate.bias.fill_(torch.log(torch.tensor(3.0)))
    functional = torch.randn(2, 6, 3)
    structural = torch.randn(2, 6, 3)
    (fused, gates) = fusion(functional, structural)
    assert gates.shape == (2, 6, 1)
    torch.testing.assert_close(gates, torch.full_like(gates, 0.75))
    torch.testing.assert_close(fused, 0.75 * functional + 0.25 * structural)


def test_version_zero_structural_branch():
    root = Path(__file__).resolve().parents[1]
    model = load_checkpoint(root / "checkpoints/v0/brainsymphony.pt")
    assert model.config["structural"]
    assert not hasattr(model, "fusion")
    regions = model.config["num_rois"]
    adjacency = torch.randn(1, regions, regions) * 0.05
    adjacency = (adjacency + adjacency.transpose(-1, -2)) / 2
    with torch.inference_mode():
        result = model(adjacency=adjacency, reconstruct=False)
    assert result["roi_embeddings"].shape == (1, regions, 128)
    assert torch.isfinite(result["roi_embeddings"]).all()
    with pytest.raises(ValueError, match="independent modality branches"):
        with torch.inference_mode():
            model(
                fmri=torch.randn(1, regions, model.config["time_steps"]),
                adjacency=adjacency,
                reconstruct=False,
            )


@pytest.mark.parametrize("mode", ["gradient", "mixed"])
def test_external_gradient_maps(mode, monkeypatch):
    model = BrainSymphony(small_config(mode)).eval()
    signal = torch.randn(2, 6, 8)
    maps = torch.randn(6, 2)

    def unexpected_computation(*args, **kwargs):
        raise AssertionError(
            "External maps should bypass internal gradient extraction."
        )

    monkeypatch.setattr(
        "brainsymphony.positions.functional_gradients", unexpected_computation
    )
    with torch.inference_mode():
        shared = model(fmri=signal, gradient_maps=maps, reconstruct=False)[
            "roi_embeddings"
        ]
        batched = model(
            fmri=signal, gradient_maps=maps.expand(2, -1, -1), reconstruct=False
        )["roi_embeddings"]
        changed = model(fmri=signal, gradient_maps=maps + 1, reconstruct=False)[
            "roi_embeddings"
        ]
    torch.testing.assert_close(shared, batched)
    assert not torch.allclose(shared, changed)
    with pytest.raises(ValueError, match="matching this model"):
        model(fmri=signal, gradient_maps=torch.randn(6, 3), reconstruct=False)
    with pytest.raises(ValueError, match="finite"):
        model(
            fmri=signal,
            gradient_maps=torch.full((6, 2), float("nan")),
            reconstruct=False,
        )
    with pytest.raises(ValueError, match="unmasked inference"):
        model.functional(
            signal,
            visible=torch.ones_like(signal, dtype=torch.bool),
            gradient_maps=maps,
        )
    with pytest.raises(ValueError, match="masked pretraining"):
        model.pretraining_loss({"fmri": signal, "gradient_maps": maps}, "spatial")


def test_external_maps_require_gradient_positions():
    model = BrainSymphony(small_config()).eval()
    with pytest.raises(ValueError, match="gradient or mixed"):
        model(fmri=torch.randn(2, 6, 8), gradient_maps=torch.randn(6, 2))
    with pytest.raises(ValueError, match="require an fMRI"):
        model(gradient_maps=torch.randn(6, 2))


@pytest.mark.parametrize("attention_type", ["first_hop", "multi_hop", "diffusion"])
def test_graph_attention_checkpoint_roundtrip(attention_type, tmp_path):
    cfg = small_config(modality="structural")
    cfg["graph"].update(attention_type=attention_type, max_hops=3, diffusion_theta=0.2)
    model = BrainSymphony(cfg).eval()
    adjacency = graph_input()
    with torch.inference_mode():
        expected = model(adjacency=adjacency)
    path = tmp_path / "model.pt"
    save_checkpoint(model, path)
    loaded = load_checkpoint(path)
    assert loaded.config["graph"]["attention_type"] == attention_type
    with torch.inference_mode():
        actual = loaded(adjacency=adjacency)
    torch.testing.assert_close(actual["roi_embeddings"], expected["roi_embeddings"])
    torch.testing.assert_close(
        actual["structural"]["reconstruction"], expected["structural"]["reconstruction"]
    )
