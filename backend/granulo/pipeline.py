"""One photo from scale and area to measured fragments, and edits of the fragment outlines."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage as ndi

from .imaging import QualityReport, RoiSpec, assess_quality, far_field_keep, rasterize, working_copy
from .measure import (
    AdmissibleGrid,
    AreaSummary,
    FragmentTable,
    admissible_grid,
    area_summary,
    ht_weights,
    measure_fragments,
)
from .psd import PhotoPSD, photo_psd
from .scale import ScaleField, ScaleRef, fit_scale_field
from .segment import VOID, EngineError, ProgressFn, SegmentationResult, get_engine
from .settings import Settings


class PipelineError(ValueError):
    """A user-fixable problem (missing scale, empty analysis area...)."""


@dataclass
class Prepared:
    rgb: np.ndarray  # working copy
    s: float  # working = original * s
    field_orig: ScaleField
    field_work: ScaleField
    k_map: np.ndarray  # float32 px/m at working resolution
    roi: np.ndarray  # bool, working resolution
    quality: QualityReport
    warnings: list[str] = field(default_factory=list)


def reference_exclusions(
    refs: list[ScaleRef], shape: tuple[int, int], s: float, margin: float = 0.35
) -> np.ndarray:
    """Mask of reference objects (spheres, markers) so they are not measured as rocks."""
    m = np.zeros(shape, np.uint8)
    for r in refs:
        meta = r.meta or {}
        if r.kind == "sphere" and meta.get("minor_px"):
            major = float(meta.get("major_px", meta["minor_px"])) * s
            minor = float(meta["minor_px"]) * s
            ax = (max(1, round(major * (0.5 + margin))), max(1, round(minor * (0.5 + margin))))
            cv2.ellipse(m, (round(r.x * s), round(r.y * s)), ax, float(meta.get("angle", 0.0)), 0, 360, 1, -1)
        elif r.kind == "aruco" and meta.get("corners"):
            pts = np.asarray(meta["corners"], np.float64) * s
            c = pts.mean(0)
            pts = c + (pts - c) * (1 + 2 * margin)
            cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    return m.astype(bool)


def prepare(
    rgb_orig: np.ndarray,
    refs: list[ScaleRef],
    roi_spec: RoiSpec | None,
    settings: Settings,
    *,
    scale_model: str = "auto",
) -> Prepared:
    if not refs:
        raise PipelineError("No scale reference: add the scale spheres (or a known length / marker) first.")
    H, W = rgb_orig.shape[:2]
    work, s = working_copy(rgb_orig, settings.segmentation.max_side)
    h, w = work.shape[:2]
    fld = fit_scale_field(refs, model=scale_model, image_shape=(H, W))
    fw = fld.scaled(s)
    k = fw.k_map(h, w).astype(np.float32)
    roi = rasterize(roi_spec or RoiSpec(), (h, w), s)
    roi &= ~reference_exclusions(refs, (h, w), s)
    roi &= k > 0
    warnings = list(fld.warnings)
    if settings.area.far_field_ratio:
        keep = far_field_keep(fw, (h, w), roi, settings.area.far_field_ratio)
        cut = float((roi & ~keep).mean())
        roi &= keep
        if cut > 0.01:
            warnings.append(
                f"{cut:.0%} of the photo is too far away to measure (scale below 1/{settings.area.far_field_ratio:g} "
                "of the nearest part) and was left out."
            )
    if roi.mean() < 0.02:
        raise PipelineError("The analysis area is empty or tiny: check the area outline and the scale.")
    q = assess_quality(work, roi)
    return Prepared(work, s, fld, fw, k, roi, q, warnings + q.warnings)


def segment(prep: Prepared, settings: Settings, progress: ProgressFn | None = None) -> SegmentationResult:
    try:
        engine = get_engine(settings.segmentation.engine)
    except KeyError as exc:
        raise PipelineError(str(exc.args[0])) from exc
    ok, why = engine.available()
    if not ok:
        raise PipelineError(f"Engine '{engine.label or engine.name}' is not available: {why}")
    params = engine.params(
        {**settings.segmentation.params, "min_fragment_px": settings.segmentation.min_fragment_px}
    )
    try:
        res = engine.segment(prep.rgb, prep.roi, prep.k_map, params, progress)
    except EngineError as exc:
        raise PipelineError(str(exc)) from exc
    res.model_sha = res.model_sha or engine.model_sha(params)
    return res


@dataclass
class Measurement:
    fragments: FragmentTable
    weights: np.ndarray  # Horvitz-Thompson, 0 for fragments touching the area boundary
    psd: PhotoPSD
    areas: AreaSummary
    grid: AdmissibleGrid


def measure(labels: np.ndarray, roi: np.ndarray, k_map: np.ndarray, settings: Settings) -> Measurement:
    n_min = settings.segmentation.min_fragment_px
    frags = measure_fragments(labels, roi, k_map)
    grid = admissible_grid(roi, k_map, labels == VOID)
    areas = area_summary(labels, roi, k_map)
    psd = photo_psd(
        frags,
        grid,
        labels,
        roi,
        k_map,
        n_min_px=n_min,
        areas=areas,
        size_metric=settings.psd.size_metric,
        w_max=settings.psd.w_max,
    )
    wts = ht_weights(frags, grid, n_min_px=n_min, w_max=settings.psd.w_max)
    return Measurement(frags, wts, psd, areas, grid)


def mle_inputs(measurements: list[Measurement], settings: Settings) -> tuple[np.ndarray, np.ndarray]:
    sizes, weights = [], []
    for m in measurements:
        f = m.fragments
        if not len(f):
            continue
        q = f.area_m2 if settings.psd.weighting == "area" else f.volume_m3()
        sel = m.weights > 0
        sizes.append(f.size(settings.psd.size_metric)[sel])
        weights.append((m.weights * q)[sel])
    if not sizes:
        return np.zeros(0), np.zeros(0)
    return np.concatenate(sizes), np.concatenate(weights)


def size_values(m: Measurement, settings: Settings) -> dict[int, float]:
    """log10 size per fragment id, for colouring overlays by size."""
    f = m.fragments
    if not len(f):
        return {}
    sz = f.size(settings.psd.size_metric)
    return {int(i): float(np.log10(max(v, 1e-6))) for i, v in zip(f.ids, sz, strict=True)}


# Gaps between touching rocks are a few pixels wide at working resolution; merging bridges up to twice this.
MERGE_GAP_PX = 8
# The label map travels as a 24-bit PNG with 0xFFFFFF kept for gaps, so fragment ids stay below that.
MAX_ID = 0xFFFFFE
SPLIT_LINE_PX = 2


class EditError(ValueError):
    """An edit that cannot be applied as asked; the message is shown to the user."""


def _is_fragment(values: np.ndarray) -> np.ndarray:
    return (values != 0) & (values != VOID)


def _next_id(labels: np.ndarray) -> int:
    ids = labels[_is_fragment(labels)]
    nxt = int(ids.max()) + 1 if ids.size else 1
    if nxt > MAX_ID:
        raise EditError("This photo has too many fragments to add another.")
    return nxt


def _existing(labels: np.ndarray, ids: Iterable[int]) -> list[int]:
    wanted = sorted({int(i) for i in ids})
    present = set(np.unique(labels[np.isin(labels, wanted)]).tolist())
    missing = [i for i in wanted if i not in present or i in (0, int(VOID))]
    if missing:
        raise EditError(
            f"Fragment {missing[0]} is not in this detection. Reload the photo: it may have been edited elsewhere."
        )
    return wanted


def _to_work(points: Sequence[Sequence[float]], s: float) -> np.ndarray:
    return np.round(np.asarray(points, np.float64).reshape(-1, 2) * s).astype(np.int32)


def _drop_crumbs(labels: np.ndarray, fid: int, min_px: float) -> None:
    """Keep only the largest connected piece of a fragment; pieces and fragments under ``min_px`` become fines."""
    frag = labels == fid
    if not frag.any():
        return
    n, comp, stats, _ = cv2.connectedComponentsWithStats(frag.astype(np.uint8), connectivity=8)
    keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    labels[frag & (comp != keep)] = 0
    if stats[keep, cv2.CC_STAT_AREA] < min_px:
        labels[comp == keep] = 0


def delete(labels: np.ndarray, ids: Iterable[int]) -> None:
    """The fragments become unresolved material (counted as fines where they are too small to see)."""
    labels[np.isin(labels, _existing(labels, ids))] = 0


def merge(labels: np.ndarray, roi: np.ndarray, ids: Iterable[int]) -> int:
    """Join touching fragments into one, filling the gaps between them; returns the id kept."""
    ids = _existing(labels, ids)
    if len(ids) < 2:
        raise EditError("Choose at least two fragments to merge.")
    union = np.isin(labels, ids)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * MERGE_GAP_PX + 1,) * 2)
    closed = cv2.morphologyEx(union.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    n, _ = cv2.connectedComponents(closed, connectivity=8)
    if n - 1 > 1:
        raise EditError("Only fragments that touch can be merged.")
    filled = ndi.binary_fill_holes(closed.astype(bool))
    target = ids[0]
    labels[filled & roi & (union | ~_is_fragment(labels))] = target
    return target


def split(labels: np.ndarray, line: Sequence[Sequence[float]], s: float, min_px: float) -> list[int]:
    """Cut every fragment the line crosses from edge to edge; returns the ids of the new pieces."""
    pts = _to_work(line, s)
    if len(pts) < 2:
        raise EditError("Draw the cut with at least two points.")
    cut = np.zeros(labels.shape, np.uint8)
    cv2.polylines(cut, [pts], isClosed=False, color=1, thickness=SPLIT_LINE_PX)
    cut = cut.astype(bool)
    crossed = np.unique(labels[cut])
    crossed = crossed[_is_fragment(crossed)]
    nxt = _next_id(labels)
    new: list[int] = []
    for fid in crossed.tolist():
        frag = labels == fid
        n, comp, stats, _ = cv2.connectedComponentsWithStats((frag & ~cut).astype(np.uint8), connectivity=4)
        areas = stats[1:, cv2.CC_STAT_AREA]
        if (areas >= min_px).sum() < 2:
            continue  # the line only grazes this fragment
        labels[frag & cut] = VOID  # the cut is a gap between the two rocks
        keep = 1 + int(np.argmax(areas))
        for i in range(1, n):
            if i == keep:
                continue
            piece = comp == i
            if areas[i - 1] < min_px:
                labels[piece] = 0
            else:
                labels[piece] = nxt
                new.append(nxt)
                nxt += 1
    if not new:
        raise EditError("Draw the cut across a fragment, from one edge to the other.")
    return new


def add(
    labels: np.ndarray, roi: np.ndarray, polygon: Sequence[Sequence[float]], s: float, min_px: float
) -> int:
    """Outline a rock the detection missed (or redraw a wrong one); returns its id.

    The outline wins over whatever was inside it: fragments it covers keep only their largest remaining piece.
    """
    pts = _to_work(polygon, s)
    if len(pts) < 3:
        raise EditError("An outline needs at least three corners.")
    inside = np.zeros(labels.shape, np.uint8)
    cv2.fillPoly(inside, [pts], 1)
    inside = inside.astype(bool) & roi
    if inside.sum() < max(min_px, 1):
        raise EditError("The outline is too small, or outside the analysis area.")
    covered = np.unique(labels[inside])
    covered = covered[_is_fragment(covered)]
    nid = _next_id(labels)
    labels[inside] = nid
    for fid in covered.tolist():
        _drop_crumbs(labels, fid, min_px)
    return nid


def apply_edits(
    labels: np.ndarray, roi: np.ndarray, ops: Sequence[dict], *, s: float = 1.0, min_px: float = 12.0
) -> np.ndarray:
    """Apply edit operations in order to a copy of ``labels``.

    Each op is ``{"op": "delete" | "merge", "ids": [...]}``, ``{"op": "split", "line": [[x, y], ...]}`` or
    ``{"op": "add", "polygon": [[x, y], ...]}``, with points in photo pixels.
    """
    out = labels.astype(np.uint32, copy=True)
    for op in ops:
        kind = op.get("op")
        if kind == "delete":
            delete(out, op.get("ids", []))
        elif kind == "merge":
            merge(out, roi, op.get("ids", []))
        elif kind == "split":
            split(out, op.get("line", []), s, min_px)
        elif kind == "add":
            add(out, roi, op.get("polygon", []), s, min_px)
        else:
            raise EditError(f"Unknown edit '{kind}'.")
    return out
