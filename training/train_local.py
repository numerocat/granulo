"""Fine-tune Cellpose-SAM on this computer (step 4, local option, of training/README.md).

    uv sync --extra cellpose
    uv run python training/train_local.py training/data/tiles --name site-a-v1

A CUDA GPU is used when PyTorch sees one. The app installs the CPU build of PyTorch, on which training is only
practical for a smoke test (a few tiles, one epoch): use the notebook on a free GPU for real training.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tiles", type=Path, help="tile folder written by granulo train tiles")
    ap.add_argument("--name", required=True, help="run name: lower-case letters, digits, '.', '_' or '-'")
    ap.add_argument("--out", type=Path, default=HERE / "runs", help="runs folder (default: %(default)s)")
    ap.add_argument("--base", default="cpsam_v2", help="model to start from (default: cpsam_v2)")
    ap.add_argument("--epochs", type=int, default=100, help="passes over the training tiles (default: 100)")
    ap.add_argument("--lr", type=float, default=1e-5, help="learning rate (default: 1e-5)")
    ap.add_argument("--weight-decay", type=float, default=0.1, help="weight decay (default: 0.1)")
    ap.add_argument(
        "--batch", type=int, default=8, help="tiles per training step (default: 8; lower on small GPUs)"
    )
    ap.add_argument("--limit", type=int, help="use only the first N tiles of each split (smoke tests)")
    ap.add_argument("--cpu", action="store_true", help="train on the CPU even if a GPU is available")
    ap.add_argument("--overwrite", action="store_true", help="replace an earlier run with the same name")
    args = ap.parse_args(argv)

    import re

    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}", args.name):
        print(
            "Error: the name uses lower-case letters, digits, '.', '_' and '-' (at most 64).", file=sys.stderr
        )
        return 1
    try:
        import granulo.settings  # noqa: F401  (built-in Cellpose models are kept in models/builtin/cellpose)
    except ImportError:
        pass
    try:
        import cellpose  # noqa: F401
        import torch
    except ImportError:
        print("Error: Cellpose is not installed. Run: uv sync --extra cellpose", file=sys.stderr)
        return 1
    gpu = torch.cuda.is_available() and not args.cpu
    if not gpu:
        print(
            "Training on the CPU: fine for a smoke test, far too slow for real training (use the notebook)."
        )

    import cellpose_train

    try:
        run = cellpose_train.train(
            args.tiles,
            args.out,
            args.name,
            base=args.base,
            epochs=args.epochs,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            batch_size=args.batch,
            limit=args.limit,
            gpu=gpu,
            overwrite=args.overwrite,
        )
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Next: uv run granulo train evaluate {args.tiles} --model {run} --model {args.base}")
    print(f"Then: uv run granulo models register {run}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
