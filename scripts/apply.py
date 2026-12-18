"""Apply a versioned checkpoint to batches supplied by the caller."""

import argparse
from pathlib import Path

import torch
from _interface import batch_factory, cpu_tree, to_device

from brainsymphony import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "checkpoints/v0/brainsymphony.pt",
    )
    parser.add_argument(
        "--batches",
        required=True,
        help="Importable module:function returning tensor dictionaries.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--reconstruct", action="store_true")
    parser.add_argument("--attention", action="store_true")
    args = parser.parse_args()
    model = load_checkpoint(args.checkpoint, args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    count = 0
    with torch.inference_mode():
        for count, batch in enumerate(batch_factory(args.batches)(), 1):
            batch = to_device(batch, args.device)
            result = model(
                fmri=batch.get("fmri"),
                adjacency=batch.get("adjacency"),
                reconstruct=args.reconstruct,
                return_attention=args.attention,
                gradient_maps=batch.get("gradient_maps"),
            )
            destination = args.output / f"batch_{count:06d}.pt"
            if destination.exists():
                raise FileExistsError(destination)
            torch.save(cpu_tree(result), destination)
    if not count:
        raise ValueError("The batch factory returned no batches.")
    print(f"Saved {count} output batches to {args.output}")


if __name__ == "__main__":
    main()
