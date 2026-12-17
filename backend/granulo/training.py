"""Training data: export of reviewed outlines, tiles, metrics, evaluation and trained runs."""

from __future__ import annotations

import json
import math
import re
import time
import unicodedata
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from sqlmodel import Session, select

from . import __version__
from .db import Analysis, Image, Project, Site
from .imaging import encode_png, load_image, working_copy
from .measure import measure_fragments
from .segment import VOID, file_sha256
from .segment_cellpose import CustomModelEngine, register_model
from .settings import Settings
from .storage import Storage, atomic_write

EXPORT_FORMAT = "granulo-training-export"
FORMAT_VERSION = 1

# codes of regions/<stem>_regions.png
OUTSIDE, UNOUTLINED, GAP, FRAGMENT = 0, 1, 2, 3

Log = Callable[[str], None]


class DatasetError(ValueError):
    """The export cannot be written; the message says why."""


def plural(n: int, word: str) -> str:
    """``1 photo``, ``2 photos``: counts in messages."""
    return f"{n} {word}" + ("" if n == 1 else "s")


def photo_stem(project_id: int, image_id: int, filename: str) -> str:
    """A unique, file-system-safe name for a photo: ``b<project>-p<photo>-<ascii name>``."""
    base = unicodedata.normalize("NFKD", Path(filename).stem).encode("ascii", "ignore").decode()
    base = re.sub(r"[^A-Za-z0-9_-]+", "-", base).strip("-_")[:40] or "photo"
    return f"b{project_id}-p{image_id}-{base}"


def _lineage(session: Session, a: Analysis) -> list[Analysis]:
    """The analysis and its ancestors, oldest first."""
    chain = [a]
    seen = {a.id}
    while chain[-1].parent_id is not None and chain[-1].parent_id not in seen:
        parent = session.get(Analysis, chain[-1].parent_id)
        if parent is None:
            break
        seen.add(parent.id)
        chain.append(parent)
    return chain[::-1]


def select_photos(
    session: Session, projects: Sequence[str] | None = None, *, edited_only: bool = False
) -> list[tuple[Project, Image, Analysis, int]]:
    """Photos whose current analysis is finished, as (project, image, analysis, number of edit revisions)."""
    rows = session.exec(select(Project).order_by(Project.id)).all()
    if projects:
        wanted = {b.strip() for b in projects if b.strip()}
        rows = [b for b in rows if str(b.id) in wanted or b.name in wanted]
        found = {str(b.id) for b in rows} | {b.name for b in rows}
        missing = sorted(wanted - found)
        if missing:
            raise DatasetError(f"No project named or numbered {', '.join(missing)}.")
    out = []
    for project in rows:
        images = session.exec(select(Image).where(Image.project_id == project.id).order_by(Image.id)).all()
        for image in images:
            a = session.get(Analysis, image.current_analysis_id) if image.current_analysis_id else None
            if a is None or a.status != "done":
                continue
            edits = sum(1 for x in _lineage(session, a) if x.kind == "edit")
            if edited_only and edits == 0:
                continue
            out.append((project, image, a, edits))
    return out


def _sequential(labels: np.ndarray, keep: np.ndarray) -> tuple[np.ndarray, int]:
    """Fragments inside ``keep`` renumbered 1...N as uint16; 0 everywhere else."""
    ids = np.unique(labels[keep])
    if ids.size > np.iinfo(np.uint16).max:
        raise DatasetError(f"{ids.size} fragments do not fit a 16-bit mask.")
    out = np.zeros(labels.shape, np.uint16)
    out[keep] = (np.searchsorted(ids, labels[keep]) + 1).astype(np.uint16)
    return out, int(ids.size)


def coco_annotations(masks: np.ndarray, image_id: int, first_id: int) -> list[dict]:
    """COCO instance annotations (outer outlines as polygons, in pixel corners) for a 1...N mask."""
    anns = []
    for i, sl in enumerate(ndi.find_objects(masks), start=1):
        if sl is None:
            continue
        crop = (masks[sl] == i).astype(np.uint8)
        contours, _ = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        y0, x0 = sl[0].start, sl[1].start
        polys = []
        for c in contours:
            if len(c) < 3:
                continue
            pts = c.reshape(-1, 2).astype(np.float64) + (x0, y0)
            polys.append([round(float(v), 1) for v in pts.reshape(-1)])
        if not polys:
            continue
        h, w = crop.shape
        anns.append(
            {
                "id": first_id + len(anns),
                "image_id": image_id,
                "category_id": 1,
                "segmentation": polys,
                "area": int(crop.sum()),
                "bbox": [int(x0), int(y0), int(w), int(h)],
                "iscrowd": 0,
            }
        )
    return anns


def _write(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, encode_png(arr))


def _iso(t: datetime | None) -> str | None:
    if t is None:
        return None
    return (t if t.tzinfo else t.replace(tzinfo=UTC)).isoformat()


def export_photo(
    storage: Storage, project: Project, site: str, image: Image, a: Analysis, edits: int, out: Path
) -> tuple[dict, np.ndarray]:
    """Write one photo's image, mask and region files; return its dataset entry and its 1...N mask."""
    st = Settings.model_validate(a.settings)
    labels, roi = storage.load_labels(a.id)
    rgb = load_image(storage.original(image.sha256, image.mime)).rgb
    work, s = working_copy(rgb, st.segmentation.max_side)
    if work.shape[:2] != labels.shape:
        raise DatasetError(
            f"the outlines ({labels.shape[1]}x{labels.shape[0]}) do not match the photo's working size "
            f"({work.shape[1]}x{work.shape[0]}); run a new detection"
        )
    roi = roi.astype(bool)
    frag = roi & (labels > 0) & (labels != VOID)
    masks, n = _sequential(labels, frag)
    regions = np.zeros(labels.shape, np.uint8)
    regions[roi] = UNOUTLINED
    regions[roi & (labels == VOID)] = GAP
    regions[frag] = FRAGMENT

    stem = photo_stem(project.id, image.id, image.filename)
    files = {
        "image": f"images/{stem}.png",
        "masks": f"masks/{stem}_masks.png",
        "regions": f"regions/{stem}_regions.png",
    }
    _write(out / files["image"], work)
    _write(out / files["masks"], masks)
    _write(out / files["regions"], regions)

    rock = int(np.count_nonzero(regions == UNOUTLINED)) + int(np.count_nonzero(frag))
    entry: dict[str, Any] = {
        "stem": stem,
        **files,
        "project_id": project.id,
        "project": project.name,
        "site": site,
        "image_id": image.id,
        "photo": image.filename,
        "photo_sha256": image.sha256,
        "taken_at": _iso(image.taken_at),
        "analysis_id": a.id,
        "revision": a.revision,
        "engine": a.engine,
        "edit_revisions": edits,
        "width": int(work.shape[1]),
        "height": int(work.shape[0]),
        "original_width": int(rgb.shape[1]),
        "original_height": int(rgb.shape[0]),
        "working_scale": float(s),
        "scale_field": a.scale,
        "min_fragment_px": st.segmentation.min_fragment_px,
        "fragments": n,
        "area_fraction": round(float(roi.mean()), 4),
        # share of the rock in the analysis area that is outlined: rock left unoutlined is learned as background
        "outlined_fraction": round(float(np.count_nonzero(frag)) / rock, 4) if rock else 0.0,
    }
    return entry, masks


def export_dataset(
    session: Session,
    storage: Storage,
    out: Path,
    *,
    projects: Sequence[str] | None = None,
    edited_only: bool = False,
    coco: bool = True,
    log: Log = print,
) -> dict:
    """Export every selected photo; returns the dataset description (also written as ``dataset.json``)."""
    out = Path(out)
    if out.exists() and any(out.iterdir()) and not (out / "dataset.json").exists():
        raise DatasetError(f"{out} is not empty and holds no earlier export: choose an empty or new folder.")
    photos = select_photos(session, projects, edited_only=edited_only)
    if not photos:
        what = "with edited outlines " if edited_only else ""
        raise DatasetError(f"There are no analysed photos {what}to export.")
    out.mkdir(parents=True, exist_ok=True)
    sites = {s.id: s.name for s in session.exec(select(Site)).all()}

    items: list[dict] = []
    skipped: list[dict] = []
    coco_images: list[dict] = []
    coco_anns: list[dict] = []
    for project, image, a, edits in photos:
        try:
            entry, masks = export_photo(
                storage, project, sites.get(project.site_id, ""), image, a, edits, out
            )
        except (DatasetError, OSError, KeyError, ValueError) as exc:
            skipped.append({"project": project.name, "photo": image.filename, "reason": str(exc)})
            log(f"  skipped {project.name} / {image.filename}: {exc}")
            continue
        items.append(entry)
        note = "" if edits else "  (outlines not edited)"
        log(f"  {project.name} / {image.filename}: {entry['fragments']} fragments{note}")
        if coco:
            cid = len(coco_images) + 1
            coco_images.append(
                {"id": cid, "file_name": entry["image"], "width": entry["width"], "height": entry["height"]}
            )
            coco_anns.extend(coco_annotations(masks, cid, len(coco_anns) + 1))

    created = datetime.now(UTC).isoformat(timespec="seconds")
    if coco:
        doc = {
            "info": {
                "description": "Granulo training export",
                "version": __version__,
                "date_created": created,
            },
            "images": coco_images,
            "annotations": coco_anns,
            "categories": [{"id": 1, "name": "rock fragment", "supercategory": "rock"}],
        }
        atomic_write(out / "annotations.coco.json", json.dumps(doc).encode("utf-8"))
    dataset = {
        "format": EXPORT_FORMAT,
        "format_version": FORMAT_VERSION,
        "created": created,
        "granulo_version": __version__,
        "regions": {"outside": OUTSIDE, "unoutlined_rock": UNOUTLINED, "void": GAP, "fragment": FRAGMENT},
        "items": items,
        "skipped": skipped,
    }
    atomic_write(out / "dataset.json", (json.dumps(dataset, indent=2) + "\n").encode("utf-8"))
    return dataset


def read_dataset(folder: Path) -> dict:
    path = Path(folder) / "dataset.json"
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise DatasetError(
            f"There is no dataset.json in {folder}: run granulo export-dataset first."
        ) from exc
    if d.get("format") != EXPORT_FORMAT:
        raise DatasetError(f"{path} is not a Granulo training export.")
    if int(d.get("format_version", 0)) > FORMAT_VERSION:
        raise DatasetError(f"{path} was written by a newer version of Granulo.")
    return d


@dataclass
class MatchCounts:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    iou_sum: float = 0.0  # summed IoU of the matched pairs

    def __iadd__(self, other: MatchCounts) -> MatchCounts:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn
        self.iou_sum += other.iou_sum
        return self

    @property
    def ap(self) -> float:
        d = self.tp + self.fp + self.fn
        return self.tp / d if d else 1.0

    @property
    def precision(self) -> float:
        d = self.tp + self.fp
        return self.tp / d if d else 1.0

    @property
    def recall(self) -> float:
        d = self.tp + self.fn
        return self.tp / d if d else 1.0

    @property
    def f1(self) -> float:
        d = 2 * self.tp + self.fp + self.fn
        return 2 * self.tp / d if d else 1.0

    @property
    def mean_iou(self) -> float:
        return self.iou_sum / self.tp if self.tp else 0.0

    def to_dict(self) -> dict:
        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "ap": self.ap,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "mean_iou": self.mean_iou,
        }


def _dense(labels: np.ndarray) -> tuple[np.ndarray, int]:
    """Labels renumbered 1...N in order (masks made elsewhere may skip numbers); 0 stays background."""
    ids = np.unique(labels)
    ids = ids[ids > 0]
    out = np.zeros(labels.shape, np.int64)
    m = labels > 0
    out[m] = np.searchsorted(ids, labels[m]) + 1
    return out, int(ids.size)


def iou_matrix(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """IoU of every reference fragment (rows) with every predicted one (columns), in label order."""
    gt, g = _dense(gt)
    pred, p = _dense(pred)
    if g == 0 or p == 0:
        return np.zeros((g, p))
    both = (gt > 0) & (pred > 0)
    inter = np.bincount(gt[both] * (p + 1) + pred[both], minlength=(g + 1) * (p + 1)).reshape(g + 1, p + 1)
    area_g = np.bincount(gt.ravel(), minlength=g + 1).astype(float)
    area_p = np.bincount(pred.ravel(), minlength=p + 1).astype(float)
    union = area_g[:, None] + area_p[None, :] - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = np.where(union > 0, inter / union, 0.0)
    return iou[1:, 1:]


def match(gt: np.ndarray, pred: np.ndarray, threshold: float = 0.5) -> MatchCounts:
    """One-to-one matching of fragments by IoU (0 = background in both maps)."""
    iou = iou_matrix(gt, pred)
    g, p = iou.shape
    if g == 0 or p == 0:
        return MatchCounts(0, p, g)
    rows, cols = linear_sum_assignment(-iou)
    good = iou[rows, cols] >= threshold
    tp = int(good.sum())
    return MatchCounts(tp, p - tp, g - tp, float(iou[rows, cols][good].sum()))


def tile_k_map(k: list[float], height: int, width: int) -> np.ndarray:
    a, bx, by = k
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    return (a + bx * xx + by * yy).astype(np.float32)


def fragment_sizes(labels: np.ndarray, k: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Sizes (ellipse minor axis, m) and real areas (m^2) of the fragments of a 1...N label map."""
    h, w = labels.shape
    frags = measure_fragments(labels.astype(np.uint32), np.ones((h, w), bool), tile_k_map(k, h, w))
    return frags.minor_m, frags.area_m2


@dataclass
class SizeCurve:
    """Sizes and area weights pooled over tiles."""

    sizes: list[np.ndarray] = field(default_factory=list)
    weights: list[np.ndarray] = field(default_factory=list)

    def add(self, sizes: np.ndarray, weights: np.ndarray) -> None:
        self.sizes.append(np.asarray(sizes, float))
        self.weights.append(np.asarray(weights, float))

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.sizes:
            return np.zeros(0), np.zeros(0)
        x, w = np.concatenate(self.sizes), np.concatenate(self.weights)
        order = np.argsort(x, kind="stable")
        return x[order], w[order]

    def quantile(self, q: float) -> float | None:
        """Size at which a share ``q`` of the area passes (interpolated on log size)."""
        x, w = self.arrays()
        if x.size == 0 or w.sum() <= 0:
            return None
        cum = np.cumsum(w) / w.sum()
        return float(np.exp(np.interp(q, cum, np.log(np.maximum(x, 1e-9)))))

    def cdf(self, at: np.ndarray) -> np.ndarray:
        x, w = self.arrays()
        if x.size == 0 or w.sum() <= 0:
            return np.zeros_like(at, float)
        cum = np.concatenate([[0.0], np.cumsum(w) / w.sum()])
        return cum[np.searchsorted(x, at, side="right")]


def ks_distance(a: SizeCurve, b: SizeCurve) -> float | None:
    """Largest difference in share passing between two area-weighted size curves."""
    xa, _ = a.arrays()
    xb, _ = b.arrays()
    if xa.size == 0 or xb.size == 0:
        return None
    at = np.union1d(xa, xb)
    return float(np.max(np.abs(a.cdf(at) - b.cdf(at))))


def size_errors(reference: SizeCurve, predicted: SizeCurve) -> dict:
    """P50 and P80 of both curves, the relative errors, and the KS distance."""
    out: dict = {}
    for q, key in ((0.5, "p50"), (0.8, "p80")):
        r, p = reference.quantile(q), predicted.quantile(q)
        out[f"{key}_reference_m"] = r
        out[f"{key}_predicted_m"] = p
        out[f"{key}_error"] = (p / r - 1.0) if r and p else None
    out["ks"] = ks_distance(reference, predicted)
    return out


TILES_FORMAT = "granulo-training-tiles"
FORMAT_VERSION = 1

Log = Callable[[str], None]


def read_png(path: Path, flags: int = cv2.IMREAD_UNCHANGED) -> np.ndarray:
    """Read a PNG (paths with any characters); RGB order for colour images."""
    arr = cv2.imdecode(np.fromfile(str(path), np.uint8), flags)
    if arr is None:
        raise DatasetError(f"{path} cannot be read.")
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB) if arr.ndim == 3 else arr


def tile_origins(size: int, tile: int) -> list[int]:
    """Start positions covering ``size`` with tiles of ``tile`` px, evenly spread, overlapping as little as needed."""
    if size <= tile:
        return [0]
    n = math.ceil(size / tile)
    return [round(i * (size - tile) / (n - 1)) for i in range(n)]


def tile_scale(field: dict, s: float, zoom: float, x0: int, y0: int) -> list[float]:
    """Affine scale (a, bx, by) of a tile's pixels, from the photo's field in original pixels.

    Original -> working (*s) -> zoomed (*zoom) -> tile (-x0, -y0): k_t(u, v) = z*s*a + bx*(u + x0) + by*(v + y0).
    """
    a, bx, by = float(field["a"]), float(field["bx"]), float(field["by"])
    return [zoom * s * a + bx * x0 + by * y0, bx, by]


def _resize(arr: np.ndarray, zoom: float, nearest: bool) -> np.ndarray:
    if zoom == 1.0:
        return arr
    h, w = arr.shape[:2]
    size = (max(1, round(w * zoom)), max(1, round(h * zoom)))
    interp = cv2.INTER_NEAREST if nearest else (cv2.INTER_AREA if zoom < 1 else cv2.INTER_CUBIC)
    return cv2.resize(arr, size, interpolation=interp)


def split_units(units: list[str], val: float, seed: int) -> set[str]:
    """The units (photos or projects) that go to validation: a seeded draw of round(val*n), at least one if n >= 2."""
    if val <= 0 or len(units) < 2:
        return set()
    order = sorted(units)
    np.random.default_rng(seed).shuffle(order)
    n_val = min(len(order) - 1, max(1, round(val * len(order))))
    return set(order[:n_val])


def _renumber(masks: np.ndarray) -> tuple[np.ndarray, int]:
    ids = np.unique(masks)
    ids = ids[ids > 0]
    out = np.zeros(masks.shape, np.uint16)
    keep = masks > 0
    out[keep] = (np.searchsorted(ids, masks[keep]) + 1).astype(np.uint16)
    return out, int(ids.size)


def zip_tiles(folder: Path, dest: Path) -> None:
    """Zip a tile folder with its files at the top of the archive (earlier evaluations left out)."""
    tmp = dest.with_name(dest.name + ".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:  # PNGs are already compressed
        for p in sorted(folder.rglob("*")):
            rel = p.relative_to(folder)
            if p.is_file() and rel.parts[0] != "evaluation":
                z.write(p, rel.as_posix())
    tmp.replace(dest)


def prepare_tiles(
    export_dir: Path,
    out_dir: Path,
    *,
    tile: int = 512,
    zoom: float = 1.0,
    min_area: float = 0.9,
    min_outlined: float = 0.5,
    min_fragments: int = 5,
    val: float = 0.2,
    split_by: Literal["photo", "project"] = "photo",
    seed: int = 0,
    log: Log = print,
) -> dict:
    """Cut training and validation tiles; returns the description written to ``tiles.json``."""
    if tile < 256:
        raise DatasetError("Tiles must be at least 256 px: Cellpose-SAM trains on crops of 256 to 384 px.")
    if not 0.05 <= zoom <= 8:
        raise DatasetError("The zoom must be between 0.05 and 8.")
    export_dir, out_dir = Path(export_dir), Path(out_dir)
    data = read_dataset(export_dir)
    items = data["items"]
    if not items:
        raise DatasetError("The export holds no photos.")
    if out_dir.exists() and any(out_dir.iterdir()) and not (out_dir / "tiles.json").exists():
        raise DatasetError(
            f"{out_dir} is not empty and holds no earlier tiles: choose an empty or new folder."
        )
    for split in ("train", "val"):  # a new run replaces the tiles of an earlier one
        for old in (out_dir / split).glob("*.png") if (out_dir / split).is_dir() else []:
            old.unlink()

    unit_of = (lambda it: it["photo_sha256"]) if split_by == "photo" else (lambda it: str(it["project_id"]))
    val_units = split_units(sorted({unit_of(it) for it in items}), val, seed)

    tiles: list[dict] = []
    skipped = {"outside_area": 0, "rock_not_outlined": 0, "few_fragments": 0}
    diameters: dict[str, list[np.ndarray]] = {"train": [], "val": []}
    for it in items:
        split = "val" if unit_of(it) in val_units else "train"
        rgb0 = read_png(export_dir / it["image"], cv2.IMREAD_COLOR)
        rgb = _resize(rgb0, zoom, nearest=False)
        z = rgb.shape[1] / rgb0.shape[1]  # the zoom actually applied (sizes are rounded to whole pixels)
        masks = _resize(read_png(export_dir / it["masks"]), zoom, nearest=True)
        regions = _resize(read_png(export_dir / it["regions"]), zoom, nearest=True)
        h, w = masks.shape
        kept = 0
        for y0 in tile_origins(h, tile):
            for x0 in tile_origins(w, tile):
                sl = np.s_[y0 : y0 + tile, x0 : x0 + tile]
                reg = regions[sl]
                inside = reg != OUTSIDE
                if inside.mean() < min_area:
                    skipped["outside_area"] += 1
                    continue
                frag = reg == FRAGMENT
                rock = int(np.count_nonzero(frag)) + int(np.count_nonzero(reg == UNOUTLINED))
                outlined = np.count_nonzero(frag) / rock if rock else 0.0
                if outlined < min_outlined:
                    skipped["rock_not_outlined"] += 1
                    continue
                m, n = _renumber(np.where(inside, masks[sl], 0))
                if n < min_fragments:
                    skipped["few_fragments"] += 1
                    continue
                img = rgb[sl].copy()
                img[~inside] = 0
                name = f"{it['stem']}_y{y0}_x{x0}"
                atomic_write(out_dir / split / f"{name}.png", encode_png(img))
                atomic_write(out_dir / split / f"{name}_masks.png", encode_png(m))
                areas = np.bincount(m.ravel())[1:]
                diameters[split].append(2.0 * np.sqrt(areas / math.pi))
                tiles.append(
                    {
                        "image": f"{split}/{name}.png",
                        "masks": f"{split}/{name}_masks.png",
                        "split": split,
                        "photo": it["stem"],
                        "project_id": it["project_id"],
                        "x0": x0,
                        "y0": y0,
                        "width": int(m.shape[1]),
                        "height": int(m.shape[0]),
                        "k": tile_scale(it["scale_field"], it["working_scale"], z, x0, y0),
                        "fragments": n,
                        "outlined_fraction": round(float(outlined), 4),
                        "gap_fraction": round(float(np.mean(reg == GAP)), 4),
                    }
                )
                kept += 1
        log(f"  {it['stem']}: {kept} tiles ({split})")

    counts = {
        split: {
            "photos": len({t["photo"] for t in tiles if t["split"] == split}),
            "tiles": sum(1 for t in tiles if t["split"] == split),
            "fragments": sum(t["fragments"] for t in tiles if t["split"] == split),
        }
        for split in ("train", "val")
    }
    all_d = np.concatenate(diameters["train"] + diameters["val"]) if tiles else np.zeros(0)
    stats = {f"p{q}": round(float(np.percentile(all_d, q)), 1) for q in (5, 50, 95)} if all_d.size else {}
    warnings = []
    if counts["train"]["tiles"] == 0:
        warnings.append("No training tiles: outline more of the rock, or lower --min-outlined.")
    if counts["val"]["tiles"] == 0:
        warnings.append(
            "No validation tiles ("
            + (
                "--val 0"
                if val <= 0
                else f"a single {split_by}, none to keep aside"
                if not val_units
                else "the validation photos gave no usable tiles"
            )
            + "): the model cannot be checked on photos it has not seen."
        )
    if stats and stats["p95"] > 200:
        warnings.append(
            f"Large fragments span {stats['p95']:.0f} px (95th percentile), more than the 256 to 384 px crops "
            "Cellpose trains on: try --zoom 0.5 (the model then runs at that zoom in the app)."
        )
    if stats and stats["p50"] < 12:
        warnings.append(f"Fragments are small ({stats['p50']:.0f} px median diameter): try --zoom 2.")
    for w_ in warnings:
        log(f"Warning: {w_}")

    doc = {
        "format": TILES_FORMAT,
        "format_version": FORMAT_VERSION,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "granulo_version": __version__,
        # the folder's name only: tiles.json travels to Colab or Kaggle inside tiles.zip
        "source": {"export": export_dir.name, "created": data.get("created"), "photos": len(items)},
        "tile": tile,
        "zoom": zoom,
        "min_area": min_area,
        "min_outlined": min_outlined,
        "min_fragments": min_fragments,
        "split_by": split_by,
        "val": val,
        "seed": seed,
        "counts": counts,
        "skipped": skipped,
        "diameter_px": stats,
        "warnings": warnings,
        "tiles": tiles,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write(out_dir / "tiles.json", (json.dumps(doc, indent=2) + "\n").encode("utf-8"))
    return doc


def read_tiles(folder: Path) -> dict:
    path = Path(folder) / "tiles.json"
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise DatasetError(f"There is no tiles.json in {folder}: run granulo train tiles first.") from exc
    if d.get("format") != TILES_FORMAT:
        raise DatasetError(f"{path} is not a Granulo tile set.")
    return d


RUN_FORMAT = "granulo-training-run"


def read_run(run_dir: Path) -> dict:
    """The run.json of a training run, checked: the weights must be there and match their recorded SHA-256."""
    run_dir = Path(run_dir)
    path = run_dir / "run.json"
    try:
        run = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise DatasetError(f"There is no run.json in {run_dir}: is it a training run folder?") from exc
    if run.get("format") != RUN_FORMAT:
        raise DatasetError(f"{path} is not a Granulo training run.")
    weights = run_dir / str(run.get("weights", ""))
    if not run.get("weights") or not weights.is_file():
        raise DatasetError(f"The weights file '{run.get('weights')}' is missing from {run_dir}.")
    expected = run.get("weights_sha256")
    if expected and file_sha256(weights) != expected:
        raise DatasetError(
            f"{weights.name} is not the file this run saved (its SHA-256 differs from run.json): "
            "download the run folder again."
        )
    return run


def training_record(run: dict) -> dict:
    """What the model card keeps about how the model was made (losses summarised, not listed)."""
    losses = run.get("train_losses") or []
    test = run.get("test_losses") or {}
    last_test = test[max(test, key=int)] if test else None
    return {
        "base_model": run.get("base_model"),
        "epochs": run.get("epochs"),
        "learning_rate": run.get("learning_rate"),
        "weight_decay": run.get("weight_decay"),
        "batch_size": run.get("batch_size"),
        "tiles": run.get("tiles", {}),
        "device": run.get("device"),
        "started": run.get("started"),
        "seconds": run.get("seconds"),
        "final_train_loss": losses[-1] if losses else None,
        "final_test_loss": last_test,
        "versions": run.get("versions", {}),
    }


def register_run(
    run_dir: Path,
    *,
    name: str | None = None,
    label: str | None = None,
    description: str = "",
    photo_type: str = "",
    replace: bool = False,
) -> CustomModelEngine:
    """Register a training run's weights as ``custom:<name>``, running at the zoom its tiles were cut at."""
    run_dir = Path(run_dir)
    run = read_run(run_dir)
    name = name or str(run["name"]).lower()
    zoom = float((run.get("tiles") or {}).get("zoom") or 1.0)
    tiles = run.get("tiles") or {}
    photos = sum(v or 0 for v in (tiles.get("photos") or {}).values())
    default_desc = (
        f"Fine-tuned from {run.get('base_model')} for {plural(int(run.get('epochs') or 0), 'epoch')} "
        f"on {plural(int(tiles.get('train') or 0), 'tile')}"
        + (f" from {plural(photos, 'photo')}" if photos else "")
        + "."
    )
    return register_model(
        run_dir / run["weights"],
        name,
        label or f"Trained: {name}",
        engine=str(run.get("engine") or "cellpose"),
        description=description or default_desc,
        photo_type=photo_type,
        params={"zoom": zoom},  # the model runs at the scale it was trained at
        training=training_record(run),
        replace=replace,
    )


Log = Callable[[str], None]


@dataclass
class Candidate:
    label: str
    weights: str | None = None  # model for the Cellpose engine (path or built-in name)
    pred_dir: Path | None = None  # or a folder of masks predicted elsewhere


def resolve_model(spec: str) -> Candidate:
    """A run folder, ``custom:<name>``, a weights file or a built-in model name."""
    from .segment_cellpose import PREFIX, find

    p = Path(spec)
    if p.is_dir() and (p / "run.json").is_file():
        run = read_run(p)
        return Candidate(str(run["name"]), str(p / run["weights"]))
    if spec.startswith(PREFIX):
        eng = find(spec)
        if eng is None or eng.card is None:
            raise DatasetError(f"There is no usable model named {spec}.")
        eng.verify()
        return Candidate(spec.removeprefix(PREFIX), str(eng.weights_path))
    if p.is_file():
        return Candidate(p.stem, str(p))
    if p.suffix or "/" in spec or "\\" in spec:
        raise DatasetError(f"There is no model file or run folder at {spec}.")
    return Candidate(spec, spec)  # built-in Cellpose model name


def _instances(labels: np.ndarray) -> np.ndarray:
    """Fragments renumbered 1...N; void and unresolved material are background."""
    frag = (labels > 0) & (labels != VOID)
    ids = np.unique(labels[frag])
    out = np.zeros(labels.shape, np.uint16)
    out[frag] = (np.searchsorted(ids, labels[frag]) + 1).astype(np.uint16)
    return out


def _predict(c: Candidate, rgb: np.ndarray, k: list[float]) -> np.ndarray:
    from .segment_cellpose import CellposeEngine

    eng = CellposeEngine()
    ok, why = eng.available()
    if not ok:
        raise DatasetError(why)
    h, w = rgb.shape[:2]
    res = eng.segment(rgb, np.ones((h, w), bool), tile_k_map(k, h, w), {"model": c.weights, "zoom": 1.0})
    return _instances(res.labels)


def evaluate(
    tiles_dir: Path,
    models: Sequence[str] = (),
    *,
    pred_dirs: Sequence[Path] = (),
    split: str = "val",
    out: Path | None = None,
    threshold: float = 0.5,
    log: Log = print,
) -> dict:
    tiles_dir = Path(tiles_dir)
    info = read_tiles(tiles_dir)
    entries = [t for t in info["tiles"] if t["split"] == split]
    if not entries:
        raise DatasetError(f"The tile set has no {split} tiles.")
    candidates = [resolve_model(m) for m in models] + [
        Candidate(Path(d).name, pred_dir=Path(d)) for d in pred_dirs
    ]
    if not candidates:
        raise DatasetError("Give at least one model or folder of predicted masks to evaluate.")
    if len({c.label for c in candidates}) < len(candidates):
        raise DatasetError("Two of the models have the same name: rename one run or file.")
    out = Path(out) if out is not None else tiles_dir / "evaluation"

    reference = SizeCurve()
    for t in entries:
        reference.add(*fragment_sizes(read_png(tiles_dir / t["masks"]), t["k"]))

    results = []
    for c in candidates:
        counts, curve = MatchCounts(), SizeCurve()
        t0 = time.perf_counter()
        made = 0
        for i, t in enumerate(entries, start=1):
            stem = Path(t["image"]).stem
            gt = read_png(tiles_dir / t["masks"])
            if c.pred_dir is not None:
                path = c.pred_dir / f"{stem}_pred.png"
                if not path.is_file():
                    raise DatasetError(f"{path} is missing: the predictions do not cover every {split} tile.")
                pred = read_png(path)
            else:
                cache = out / "pred" / c.label / f"{stem}_pred.png"
                if cache.is_file():
                    pred = read_png(cache)
                else:
                    pred = _predict(c, read_png(tiles_dir / t["image"]), t["k"])
                    atomic_write(cache, encode_png(pred))
                    made += 1
                    log(f"  {c.label}: tile {i}/{len(entries)} ({time.perf_counter() - t0:.0f} s)")
            counts += match(gt, pred, threshold)
            curve.add(*fragment_sizes(pred, t["k"]))
        results.append(
            {
                "model": c.label,
                "source": c.weights or str(c.pred_dir),
                "tiles": len(entries),
                "predicted_now": made,
                **counts.to_dict(),
                **size_errors(reference, curve),
            }
        )
    doc = {
        "split": split,
        "tiles": len(entries),
        "fragments": sum(t["fragments"] for t in entries),
        "iou_threshold": threshold,
        "zoom": info.get("zoom"),
        "results": results,
    }
    atomic_write(out / "evaluation.json", (json.dumps(doc, indent=2) + "\n").encode("utf-8"))
    atomic_write(out / "evaluation.md", report_markdown(doc).encode("utf-8"))
    return doc


def _pct(v: float | None, signed: bool = False) -> str:
    if v is None:
        return "-"
    return f"{v * 100:+.1f} %" if signed else f"{v * 100:.1f} %"


def _mm(v: float | None) -> str:
    return "-" if v is None else f"{v * 1000:.0f}"


def report_markdown(doc: dict) -> str:
    """The evaluation as a Markdown table, best AP first."""
    rows = sorted(doc["results"], key=lambda r: -r["ap"])
    p50_ref = rows[0]["p50_reference_m"] if rows else None
    p80_ref = rows[0]["p80_reference_m"] if rows else None
    lines = [
        f"# Evaluation on {doc['tiles']} {doc['split']} tiles ({doc['fragments']} reviewed fragments)",
        "",
        f"Matched when the overlap (IoU) is at least {doc['iou_threshold']}. "
        f"Reference curve: P50 {_mm(p50_ref)} mm, P80 {_mm(p80_ref)} mm.",
        "",
        "| Model | AP | Precision | Recall | F1 | Mean IoU | P50 (mm) | P50 error | P80 (mm) | P80 error | KS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        ks = "-" if r["ks"] is None else f"{r['ks']:.3f}"
        lines.append(
            f"| {r['model']} | {_pct(r['ap'])} | {_pct(r['precision'])} | {_pct(r['recall'])} | {_pct(r['f1'])} "
            f"| {r['mean_iou']:.2f} | {_mm(r['p50_predicted_m'])} | {_pct(r['p50_error'], True)} "
            f"| {_mm(r['p80_predicted_m'])} | {_pct(r['p80_error'], True)} | {ks} |"
        )
    lines += [
        "",
        "AP = TP / (TP + FP + FN). Sizes are ellipse minor axes in metres under each tile's scale, with the curve by "
        "area, as in the app; KS is the largest difference in share passing between the two curves.",
        "",
    ]
    return "\n".join(lines)
