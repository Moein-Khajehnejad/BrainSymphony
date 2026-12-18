"""Command-line integration using temporary synthetic inputs."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from test_models import small_config


@pytest.mark.parametrize("attention_type", ["first_hop", "multi_hop", "diffusion"])
def test_training_and_application(tmp_path, attention_type):
    root = Path(__file__).resolve().parents[1]
    (tmp_path / "batches_for_test.py").write_text(
        "import torch\n"
        "def batches():\n"
        "    torch.set_num_threads(1)\n"
        "    torch.manual_seed(7)\n"
        "    a = torch.randn(2, 6, 6)\n"
        '    yield {"fmri": torch.randn(2, 6, 8), '
        '"adjacency": (a + a.transpose(-1, -2))/2}\n'
        "def inference_batches():\n"
        "    for batch in batches():\n"
        '        yield {"fmri": batch["fmri"], "gradient_maps": torch.zeros(2, 6, 2)}\n'
    )
    config = tmp_path / "architecture.json"
    architecture = small_config("mixed", "multimodal")
    architecture["fusion_enabled"] = False
    architecture["graph"]["attention_type"] = attention_type
    config.write_text(json.dumps(architecture))
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(tmp_path), str(root / "src"), environment.get("PYTHONPATH", "")]
    )
    run = tmp_path / "run"
    train = [
        sys.executable,
        str(root / "scripts/train.py"),
        "--batches",
        "batches_for_test:batches",
        "--config",
        str(config),
        "--stages",
        "temporal,spatial,context,perceiver,structural",
        "--steps-per-epoch",
        "1",
        "--epochs",
        "1",
        "--output",
        str(run),
    ]
    subprocess.run(
        train, env=environment, check=True, capture_output=True, text=True, timeout=60
    )
    history = json.loads((run / "history.json").read_text())
    assert len(history) == 5
    outputs = tmp_path / "outputs"
    apply = [
        sys.executable,
        str(root / "scripts/apply.py"),
        "--batches",
        "batches_for_test:inference_batches",
        "--checkpoint",
        str(run / "model.pt"),
        "--output",
        str(outputs),
        "--reconstruct",
        "--attention",
    ]
    subprocess.run(
        apply, env=environment, check=True, capture_output=True, text=True, timeout=60
    )
    result = torch.load(outputs / "batch_000001.pt", weights_only=True)
    assert result["roi_embeddings"].shape == (2, 6, 8)
    assert torch.isfinite(result["fmri"]["reconstruction"]).all()
