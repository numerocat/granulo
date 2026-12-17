"""Fine-tune Cellpose-SAM on Granulo training tiles.

Self-contained: it needs only Cellpose (and the NumPy, OpenCV and PyTorch it installs), so the same file runs in
the Colab/Kaggle notebook (``train_cellpose.ipynb``, which finds it inside ``tiles.zip``) and on your own computer
(``train_local.py``).

A run writes one folder::

    <out>/<name>/<name>.pth    the trained weights (a PyTorch state dict)
    <out>/<name>/run.json      how it was trained: base model, settings, tiles, losses, times, versions, SHA-256

``granulo models register`` turns that folder into a model the app can use.
"""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

RUN_FORMAT = "granulo-training-run"
TILES_FORMAT = "granulo-training-tiles"


def read_png(path: str | Path) -> np.ndarray:
    """A PNG as an array (paths with any characters); RGB order for colour images."""
    arr = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise OSError(f"{path} cannot be read")
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB) if arr.ndim == 3 else arr


def read_tiles(tiles_dir: str | Path) -> dict:
    path = Path(tiles_dir) / "tiles.json"
    d = json.loads(path.read_text(encoding="utf-8"))
    if d.get("format") != TILES_FORMAT:
        raise ValueError(f"{path} is not a Granulo tile set (run granulo train tiles).")
    return d


def load_tiles(
    tiles_dir: str | Path, split: str, limit: int | None = None
) -> tuple[list[np.ndarray], list[np.ndarray], list[str]]:
    """Images (HxWx3 uint8), masks (HxW uint16, 0 = background) and names of one split ("train" or "val")."""
    root = Path(tiles_dir)
    entries = [t for t in read_tiles(root)["tiles"] if t["split"] == split]
    if limit is not None:
        entries = entries[:limit]
    images = [read_png(root / t["image"]) for t in entries]
    masks = [read_png(root / t["masks"]).astype(np.uint16) for t in entries]
    return images, masks, [Path(t["image"]).stem for t in entries]


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _versions() -> dict:
    from importlib.metadata import version

    import cellpose
    import torch

    try:
        cp = version("cellpose")
    except Exception:  # noqa: BLE001
        cp = getattr(cellpose, "__version__", "unknown")
    return {"cellpose": cp, "torch": torch.__version__, "python": platform.python_version()}


def load_model(model: str, gpu: bool | None = None):
    """A Cellpose model from a built-in name (cpsam_v2, cpsam) or a weights file; float32 on CPU, where it is
    several times faster than bfloat16 on processors without native bfloat16 support."""
    import torch
    from cellpose import models

    if gpu is None:
        gpu = torch.cuda.is_available()
    if Path(model).suffix and not Path(model).exists():
        raise FileNotFoundError(f"There is no weights file at {model}.")
    return models.CellposeModel(gpu=gpu, pretrained_model=str(model), use_bfloat16=bool(gpu))


def train(
    tiles_dir: str | Path,
    out_dir: str | Path,
    name: str,
    *,
    base: str = "cpsam_v2",
    epochs: int = 100,
    learning_rate: float = 1e-5,
    weight_decay: float = 0.1,
    batch_size: int = 8,
    limit: int | None = None,
    gpu: bool | None = None,
    overwrite: bool = False,
    log=print,
) -> Path:
    """Fine-tune ``base`` on the training tiles (validation tiles give the test loss); returns the run folder."""
    from cellpose import train as cp_train

    tiles_dir = Path(tiles_dir)
    run_dir = Path(out_dir) / name
    weights = run_dir / f"{name}.pth"
    if weights.exists() and not overwrite:
        raise FileExistsError(f"{weights} exists: choose another name, or overwrite it.")
    info = read_tiles(tiles_dir)
    imgs, masks, _ = load_tiles(tiles_dir, "train", limit)
    test_imgs, test_masks, _ = load_tiles(tiles_dir, "val", limit)
    if not imgs:
        raise ValueError("The tile set has no training tiles.")
    log(f"{len(imgs)} training tiles, {len(test_imgs)} validation tiles; base model {base}")

    model = load_model(base, gpu)
    device = str(model.device)
    log(f"Training on {device} for {epochs} epochs")
    run_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(UTC)
    t0 = time.perf_counter()
    saved, train_losses, test_losses = cp_train.train_seg(
        model.net,
        train_data=imgs,
        train_labels=masks,
        test_data=test_imgs or None,
        test_labels=test_masks or None,
        channel_axis=-1,
        batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        n_epochs=epochs,
        save_path=str(run_dir),
        save_every=max(epochs, 1),
        model_name=name,
        min_train_masks=1,  # granulo train tiles already dropped tiles with too few fragments
    )
    seconds = time.perf_counter() - t0
    shutil.move(str(saved), weights)
    try:
        (run_dir / "models").rmdir()
    except OSError:
        pass

    test = {str(i): float(v) for i, v in enumerate(test_losses) if v}
    record = {
        "format": RUN_FORMAT,
        "format_version": 1,
        "name": name,
        "weights": weights.name,
        "weights_sha256": sha256(weights),
        "engine": "cellpose",
        "base_model": base,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "batch_size": batch_size,
        "tiles": {
            "train": len(imgs),
            "val": len(test_imgs),
            "tile": info.get("tile"),
            "zoom": info.get("zoom", 1.0),
            "split_by": info.get("split_by"),
            "photos": {k: v.get("photos") for k, v in info.get("counts", {}).items()},
            "created": info.get("created"),
        },
        "device": device,
        "started": started.isoformat(timespec="seconds"),
        "seconds": round(seconds, 1),
        "train_losses": [float(v) for v in train_losses],
        "test_losses": test,
        "versions": _versions(),
    }
    (run_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    log(f"Saved {weights} ({seconds / 60:.1f} min)")
    return run_dir


def predict(model, images: list[np.ndarray], batch_size: int = 8) -> list[np.ndarray]:
    """Instance masks (uint16) for each image, with the Cellpose settings the app uses."""
    out = []
    for img in images:
        masks = model.eval(
            img, batch_size=batch_size, flow_threshold=0.4, cellprob_threshold=0.0, min_size=72
        )[0]
        out.append(masks.astype(np.uint16))
    return out


def write_masks(path: str | Path, masks: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", masks.astype(np.uint16))
    if not ok:
        raise OSError(f"{path} cannot be written")
    path.write_bytes(buf.tobytes())
