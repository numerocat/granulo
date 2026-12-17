"""Files on disk: originals, previews and per-analysis artefacts.

Every path is derived from a content hash or a database id, never from user input. Writes are
atomic (temp file + rename) because the API reads files the worker is producing.

"""

from __future__ import annotations

import os
import shutil
from dataclasses import fields
from pathlib import Path

import cv2
import numpy as np

from .imaging import LoadedImage, encode_jpeg
from .measure import FragmentTable

EXTENSIONS = {
    "image/jpeg": "jpg",
    "image/png": "png",
    "image/webp": "webp",
    "image/heic": "heic",
    "image/avif": "avif",
    "image/tiff": "tif",
    "image/bmp": "bmp",
}
PREVIEW_SIDE = 2048
THUMB_SIDE = 360


def resize_max(rgb: np.ndarray, side: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    s = min(1.0, side / max(h, w))
    if s >= 1.0:
        return rgb
    return cv2.resize(rgb, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


class Storage:
    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)

    def ensure(self) -> Storage:
        (self.root / "images").mkdir(parents=True, exist_ok=True)
        (self.root / "analyses").mkdir(parents=True, exist_ok=True)
        return self

    # --- images ---------------------------------------------------------------
    def _image_dir(self, sha: str) -> Path:
        if len(sha) != 64 or not all(c in "0123456789abcdef" for c in sha):
            raise ValueError("bad image hash")
        return self.root / "images" / sha[:2]

    def original(self, sha: str, mime: str) -> Path:
        return self._image_dir(sha) / f"{sha}.{EXTENSIONS.get(mime, 'bin')}"

    def preview(self, sha: str) -> Path:
        return self._image_dir(sha) / f"{sha}.preview.jpg"

    def thumb(self, sha: str) -> Path:
        return self._image_dir(sha) / f"{sha}.thumb.jpg"

    def save_image(self, data: bytes, img: LoadedImage) -> None:
        """Original bytes as uploaded, plus an upright JPEG preview and thumbnail."""
        orig = self.original(img.sha256, img.mime)
        if not orig.exists():
            atomic_write(orig, data)
        if not self.preview(img.sha256).exists():
            atomic_write(self.preview(img.sha256), encode_jpeg(resize_max(img.rgb, PREVIEW_SIDE), 88))
        if not self.thumb(img.sha256).exists():
            atomic_write(self.thumb(img.sha256), encode_jpeg(resize_max(img.rgb, THUMB_SIDE), 82))

    def remove_image(self, sha: str, mime: str) -> None:
        for p in (self.original(sha, mime), self.preview(sha), self.thumb(sha)):
            p.unlink(missing_ok=True)

    # --- analyses -------------------------------------------------------------
    def analysis_dir(self, analysis_id: int) -> Path:
        return self.root / "analyses" / str(int(analysis_id))

    def analysis_file(self, analysis_id: int, name: str) -> Path:
        if name not in ("labels.npz", "fragments.npz", "overlay.png", "labels.png"):
            raise ValueError(f"unknown analysis file {name}")
        return self.analysis_dir(analysis_id) / name

    def remove_analysis(self, analysis_id: int) -> None:
        shutil.rmtree(self.analysis_dir(analysis_id), ignore_errors=True)

    def save_labels(self, analysis_id: int, labels: np.ndarray, roi: np.ndarray) -> None:
        path = self.analysis_file(analysis_id, "labels.npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".labels.{os.getpid()}.tmp.npz")
        np.savez_compressed(tmp, labels=labels.astype(np.uint32), roi=roi.astype(bool))
        os.replace(tmp, path)

    def load_labels(self, analysis_id: int) -> tuple[np.ndarray, np.ndarray]:
        with np.load(self.analysis_file(analysis_id, "labels.npz")) as z:
            return z["labels"], z["roi"]

    def save_fragments(self, analysis_id: int, table: FragmentTable, weights: np.ndarray) -> None:
        path = self.analysis_file(analysis_id, "fragments.npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".fragments.{os.getpid()}.tmp.npz")
        cols = {f.name: getattr(table, f.name) for f in fields(table)}
        np.savez_compressed(tmp, ht_weight=np.asarray(weights, np.float64), **cols)
        os.replace(tmp, path)

    def load_fragments(self, analysis_id: int) -> tuple[FragmentTable, np.ndarray]:
        with np.load(self.analysis_file(analysis_id, "fragments.npz")) as z:
            table = FragmentTable(**{f.name: z[f.name] for f in fields(FragmentTable)})
            return table, z["ht_weight"]
