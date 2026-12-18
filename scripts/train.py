"""Train BrainSymphony using a caller-provided batch factory."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from _interface import batch_factory, to_device

from brainsymphony import (
    BrainSymphony,
    default_config,
    load_checkpoint,
    save_checkpoint,
)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batches",
        required=True,
        help="Importable module:function returning a fresh iterable of tensor dictionaries.",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--config",
        type=Path,
        help="Architecture JSON; overrides the architecture flags.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Initialize weights from a versioned checkpoint.",
    )
    parser.add_argument(
        "--modality", choices=["fmri", "structural", "multimodal"], default="fmri"
    )
    parser.add_argument(
        "--attention-type",
        choices=["first_hop", "multi_hop", "diffusion"],
        default="first_hop",
    )
    parser.add_argument("--max-hops", type=int, default=2)
    parser.add_argument("--diffusion-theta", type=float, default=0.1)
    parser.add_argument("--num-rois", type=int, default=450)
    parser.add_argument("--time-steps", type=int, default=200)
    parser.add_argument(
        "--positions", choices=["learnable", "gradient", "mixed"], default="learnable"
    )
    parser.add_argument(
        "--stages",
        help="Comma-separated stages: temporal,spatial,context,perceiver,structural.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override the component-specific epoch limit.",
    )
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--mask-ratio", type=float, default=None)
    parser.add_argument(
        "--steps-per-epoch",
        type=int,
        help="Batch count when the supplied iterable has no length.",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = arguments()
    if (
        args.epochs is not None
        and args.epochs < 1
        or (args.learning_rate is not None and args.learning_rate <= 0)
        or (args.weight_decay is not None and args.weight_decay < 0)
        or (args.warmup_epochs < 0)
    ):
        raise ValueError(
            "Use positive epochs and learning rate, and nonnegative weight decay and warmup."
        )
    if args.mask_ratio is not None and (not 0 < args.mask_ratio < 1):
        raise ValueError("mask-ratio must lie strictly between zero and one.")
    if args.config and args.checkpoint:
        raise ValueError("Choose --config or --checkpoint.")
    torch.manual_seed(args.seed)
    factory = batch_factory(args.batches)
    if args.checkpoint:
        model = load_checkpoint(args.checkpoint, args.device)
        config = model.config
    else:
        config = (
            json.loads(args.config.read_text())
            if args.config
            else default_config(
                args.num_rois,
                args.time_steps,
                args.positions,
                args.modality,
                graph_attention=args.attention_type,
            )
        )
        if args.config is None and config.get("structural"):
            config["graph"].update(
                max_hops=args.max_hops, diffusion_theta=args.diffusion_theta
            )
        model = None
    stages = (
        args.stages.split(",")
        if args.stages
        else (
            ["temporal", "spatial", "context", "perceiver"]
            if config.get("fmri")
            else []
        )
        + (["structural"] if config.get("structural") else [])
    )
    allowed = {"temporal", "spatial", "context", "perceiver", "structural"}
    if not stages or set(stages) - allowed:
        raise ValueError("Select valid training stages.")
    if any(
        (stage in {"temporal", "spatial", "context", "perceiver"} for stage in stages)
    ) and (not config.get("fmri")):
        raise ValueError("Functional stages require the fMRI branch.")
    if "structural" in stages and (not config.get("structural")):
        raise ValueError("The structural stage requires the graph branch.")
    if config.get("fmri") and config.get("structural"):
        config["fusion_enabled"] = False
    model = (model or BrainSymphony(config)).to(args.device)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    history = []
    for stage in stages:
        modules = [getattr(model, "graph" if stage == "structural" else stage)]
        model.eval()
        model.requires_grad_(False)
        for module in modules:
            module.train()
            module.requires_grad_(True)
        parameters = [
            parameter for parameter in model.parameters() if parameter.requires_grad
        ]
        epochs = (
            args.epochs
            if args.epochs is not None
            else {
                "temporal": 500,
                "spatial": 500,
                "context": 300,
                "perceiver": 500,
                "structural": 2000,
            }[stage]
        )
        learning_rate = (
            args.learning_rate
            if args.learning_rate is not None
            else 0.001
            if stage == "structural"
            else 0.0001
        )
        weight_decay = (
            args.weight_decay
            if args.weight_decay is not None
            else 0.0001
            if stage == "structural"
            else 0.01
        )
        mask_ratio = (
            args.mask_ratio
            if args.mask_ratio is not None
            else 0.2
            if stage == "structural"
            else 0.5
        )
        batches = factory()
        steps = args.steps_per_epoch
        if steps is None:
            try:
                steps = len(batches)
            except TypeError as error:
                raise ValueError(
                    "Supply --steps-per-epoch for an iterable without a length."
                ) from error
        if steps < 1:
            raise ValueError("steps-per-epoch must be positive.")
        if stage == "structural":
            optimizer = torch.optim.AdamW(
                parameters, lr=learning_rate, weight_decay=weight_decay
            )
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer, max_lr=learning_rate, steps_per_epoch=steps, epochs=epochs
            )
        else:
            (decay, no_decay) = ([], [])
            for name, parameter in model.named_parameters():
                if parameter.requires_grad:
                    exempt = parameter.ndim < 2 or any(
                        (
                            fragment in name.lower()
                            for fragment in ("bias", "norm", "alpha", "mask_token")
                        )
                    )
                    (no_decay if exempt else decay).append(parameter)
            optimizer = torch.optim.AdamW(
                [
                    {"params": decay, "weight_decay": weight_decay},
                    {"params": no_decay, "weight_decay": 0.0},
                ],
                lr=learning_rate,
                betas=(0.9, 0.95),
            )
            total_steps = epochs * steps
            warmup_steps = min(args.warmup_epochs * steps, total_steps - 1)

            def schedule(step):
                if step < warmup_steps:
                    return step / max(1, warmup_steps)
                progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                return max(0.0, 0.5 * (1 + math.cos(math.pi * progress)))

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
        for epoch in range(epochs):
            (total, count) = (0.0, 0)
            for batch in factory():
                batch = to_device(batch, args.device)
                optimizer.zero_grad(set_to_none=True)
                loss = model.pretraining_loss(batch, stage, mask_ratio)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss.")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
                optimizer.step()
                if stage != "structural":
                    scheduler.step()
                total += loss.item()
                count += 1
            if not count:
                raise ValueError("The batch factory returned no batches.")
            if count != steps:
                raise ValueError("The batch count differs from steps-per-epoch.")
            if stage == "structural":
                scheduler.step()
            record = dict(stage=stage, epoch=epoch + 1, loss=total / count)
            history.append(record)
            print(json.dumps(record), flush=True)
            save_checkpoint(model, output / "model.pt")
            (output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    print(f"Saved {output / 'model.pt'}")


if __name__ == "__main__":
    main()
