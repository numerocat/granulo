"""Segmentation engines: the common interface and registry, clean-up steps, and the classical engine."""

from __future__ import annotations

import hashlib
import json
import math
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.segmentation import watershed

VOID = np.uint32(0xFFFFFFFF)

ProgressFn = Callable[[float, str], None]


def _noop(_frac: float, _msg: str) -> None:
    return None


class EngineError(RuntimeError):
    """A problem the user can act on (missing or altered model weights, ...); the message is shown as is."""


def file_sha256(path: Path) -> str:
    """SHA-256 of a file, remembered while the file's size and modification time stay the same."""
    st = path.stat()
    return _sha256(str(path.resolve()), st.st_size, st.st_mtime_ns)


@lru_cache(maxsize=64)
def _sha256(path: str, _size: int, _mtime_ns: int) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_key(path: Path) -> str:
    """Cheap identity of a file (size and modification time) for cache keys; empty when it does not exist."""
    try:
        st = path.stat()
    except OSError:
        return ""
    return f"{st.st_size}:{st.st_mtime_ns}"


@dataclass
class SegmentationResult:
    labels: np.ndarray  # uint32, working resolution
    engine: str
    params: dict
    timings: dict[str, float] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    gap_strength: np.ndarray | None = None  # float32, 1.0 = gap threshold (for edits/merges)
    gap_mask: np.ndarray | None = None  # bool, dark gaps between fragments
    model_sha: str = ""  # SHA-256 of the model weights used ("" for engines without a model)

    @property
    def n_fragments(self) -> int:
        lab = self.labels
        return int(np.unique(lab[(lab > 0) & (lab != VOID)]).size)


class Engine(ABC):
    name: str = ""
    label: str = ""
    description: str = ""
    default_params: dict = {}
    # parameter that takes a weights file or folder, so trained models can run on this engine (None: they cannot)
    model_param: str | None = None
    # raise when the algorithm changes in a way its parameters do not show, so cached detections are not reused
    revision: int = 1

    def available(self) -> tuple[bool, str]:
        return True, ""

    def model_key(self, params: dict) -> str:
        """Cheap identity of the model weights, part of the detection cache key ("" for engines without one)."""
        return ""

    def model_sha(self, params: dict) -> str:
        """SHA-256 of the model weights, recorded with every analysis ("" for engines without one)."""
        return ""

    def cache_key(self, params: dict) -> str:
        """What this engine would produce with ``params`` (all of them, defaults included), for the detection cache."""
        blob = json.dumps(params, sort_keys=True, default=str).encode()
        return f"{self.name}@{self.revision}:{hashlib.sha256(blob).hexdigest()[:16]}:{self.model_key(params)}"

    def params(self, overrides: dict | None = None) -> dict:
        p = dict(self.default_params)
        if overrides:
            p.update({k: v for k, v in overrides.items() if v is not None})
        return p

    @abstractmethod
    def segment(
        self,
        rgb: np.ndarray,
        roi_mask: np.ndarray,
        k_map: np.ndarray,
        params: dict | None = None,
        progress: ProgressFn | None = None,
    ) -> SegmentationResult: ...

    def describe(self) -> dict:
        ok, why = self.available()
        return {
            "name": self.name,
            "label": self.label,
            "description": self.description,
            "available": ok,
            "unavailable_reason": why,
            "default_params": dict(self.default_params),
            "custom": False,
            "photo_type": "",
            "details": {},
        }


_REGISTRY: dict[str, Engine] = {}


def register(cls: type[Engine]) -> type[Engine]:
    """Class decorator: registers one shared instance of the engine under ``cls.name``."""
    _REGISTRY[cls.name] = cls()
    return cls


def _load_engines() -> None:
    # the SAM and Cellpose engines register themselves when their modules are first imported
    from . import segment_cellpose, segment_sam  # noqa: F401


def builtin_engine(name: str) -> Engine | None:
    _load_engines()
    return _REGISTRY.get(name)


def get_engine(name: str) -> Engine:
    """A built-in engine, or a trained model (``custom:<name>``, read from models/custom on every call)."""
    from . import segment_cellpose as custom

    _load_engines()
    if name.startswith(custom.PREFIX):
        found = custom.find(name)
        if found is not None:
            return found
    elif name in _REGISTRY:
        return _REGISTRY[name]
    known = [*_REGISTRY, *(e.name for e in custom.discover())]
    raise KeyError(f"Unknown segmentation engine '{name}'. Available: {', '.join(known)}")


def list_engines() -> list[dict]:
    """Built-in engines first, then the trained models in models/custom."""
    from . import segment_cellpose as custom

    _load_engines()
    return [e.describe() for e in [*_REGISTRY.values(), *custom.discover()]]


class Timer:
    def __init__(self):
        self.t0 = time.perf_counter()
        self.marks: dict[str, float] = {}
        self._last = self.t0

    def mark(self, name: str) -> None:
        now = time.perf_counter()
        self.marks[name] = round(now - self._last, 3)
        self._last = now

    def total(self) -> dict[str, float]:
        out = dict(self.marks)
        out["total"] = round(time.perf_counter() - self.t0, 3)
        return out


def relabel_sequential(labels: np.ndarray) -> np.ndarray:
    """Renumber fragments 1...N (keeps 0 and VOID)."""
    lab = labels.astype(np.uint32, copy=True)
    frag = (lab > 0) & (lab != VOID)
    ids = np.unique(lab[frag])
    if ids.size == 0:
        return lab
    lut_keys = ids
    new = np.arange(1, ids.size + 1, dtype=np.uint32)
    idx = np.searchsorted(lut_keys, lab[frag])
    lab[frag] = new[idx]
    return lab


def region_coords(labels: np.ndarray) -> dict[int, np.ndarray]:
    """{label: (n, 2) int32 array of (x, y)} for fragment labels."""
    flat = labels.ravel()
    frag = (flat > 0) & (flat != VOID)
    idx = np.nonzero(frag)[0]
    if idx.size == 0:
        return {}
    vals = flat[idx]
    order = np.argsort(vals, kind="stable")
    idx, vals = idx[order], vals[order]
    uniq, starts = np.unique(vals, return_index=True)
    w = labels.shape[1]
    out = {}
    bounds = list(starts) + [idx.size]
    for i, lab in enumerate(uniq):
        sel = idx[bounds[i] : bounds[i + 1]]
        out[int(lab)] = np.column_stack([sel % w, sel // w]).astype(np.int32)
    return out


def _hull_solidity(points: np.ndarray) -> float:
    n = points.shape[0]
    if n < 5:
        return 1.0
    hull = cv2.convexHull(points)
    area = cv2.contourArea(hull)
    perim = cv2.arcLength(hull, True)
    # pixel-count vs hull of pixel centres: add half the perimeter + 1 for the pixel footprint
    return float(min(1.0, n / (area + 0.5 * perim + 1.0)))


def boundary_stats(labels: np.ndarray, strength: np.ndarray) -> dict[tuple[int, int], tuple[int, float]]:
    """For each pair of touching fragments: (boundary length in px, mean gap strength on it)."""
    pairs_a, pairs_b, vals = [], [], []
    for a, b, sa, sb in (
        (labels[:, :-1], labels[:, 1:], strength[:, :-1], strength[:, 1:]),
        (labels[:-1, :], labels[1:, :], strength[:-1, :], strength[1:, :]),
    ):
        m = (a != b) & (a > 0) & (b > 0) & (a != VOID) & (b != VOID)
        if not np.any(m):
            continue
        aa, bb = a[m].astype(np.int64), b[m].astype(np.int64)
        lo, hi = np.minimum(aa, bb), np.maximum(aa, bb)
        pairs_a.append(lo)
        pairs_b.append(hi)
        vals.append(np.maximum(sa[m], sb[m]).astype(np.float64))
    if not pairs_a:
        return {}
    lo = np.concatenate(pairs_a)
    hi = np.concatenate(pairs_b)
    v = np.concatenate(vals)
    keys = lo * (1 << 32) + hi
    uniq, inv = np.unique(keys, return_inverse=True)
    counts = np.bincount(inv)
    sums = np.bincount(inv, weights=v)
    out = {}
    for key, c, s in zip(uniq, counts, sums, strict=True):
        out[(int(key >> 32), int(key & 0xFFFFFFFF))] = (int(c), float(s / c))
    return out


def merge_unsupported_boundaries(
    labels: np.ndarray,
    strength: np.ndarray,
    *,
    max_support: float = 0.5,
    min_solidity: float = 0.86,
    min_boundary_px: int = 4,
    min_shared_frac: float = 0.15,
) -> tuple[np.ndarray, int]:
    """Merge touching fragments whose shared boundary shows no dark gap (texture splits).

    ``strength`` is the gap-strength map normalised so 1.0 is the gap threshold. A pair is merged
    when the mean strength along its boundary is below ``max_support``, the boundary is a real
    contact (>= ``min_shared_frac`` of the smaller perimeter) and the union stays convex-ish.
    """
    stats = boundary_stats(labels, strength)
    if not stats:
        return labels, 0
    coords = region_coords(labels)
    perim = {lab: max(1.0, 2.0 * np.sqrt(np.pi * pts.shape[0])) for lab, pts in coords.items()}
    parent: dict[int, int] = {lab: lab for lab in coords}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    merged = 0
    for (a, b), (count, support) in sorted(stats.items(), key=lambda kv: kv[1][1]):
        if support >= max_support or count < min_boundary_px:
            continue
        if a not in parent or b not in parent:
            continue
        if count < min_shared_frac * min(perim[a], perim[b]):
            continue
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        pts = np.concatenate([coords[ra], coords[rb]])
        if _hull_solidity(pts) < min_solidity:
            continue
        parent[rb] = ra
        coords[ra] = pts
        del coords[rb]
        merged += 1
    if not merged:
        return labels, 0
    lut_src = np.array(list(parent.keys()), dtype=np.uint32)
    lut_dst = np.array([find(k) for k in parent], dtype=np.uint32)
    out = labels.copy()
    frag = (out > 0) & (out != VOID)
    sorter = np.argsort(lut_src)
    pos = np.searchsorted(lut_src[sorter], out[frag])
    out[frag] = lut_dst[sorter][pos]
    return out, merged


def split_on_gaps(
    labels: np.ndarray, barrier: np.ndarray, *, min_part_px: float, min_part_frac: float = 0.15
) -> tuple[np.ndarray, int]:
    """Split fragments that a barrier (deep voids) cuts into >= 2 sizeable parts.

    Barrier pixels inside a split fragment become unassigned (0); small islands join the nearest
    sizeable part.
    """
    from skimage.measure import regionprops

    out = labels.copy()
    frag_lab = np.where(out == VOID, 0, out).astype(np.int64)
    nxt = int(frag_lab.max()) + 1
    n_split = 0
    for rp in regionprops(frag_lab):
        sl = rp.slice
        region = frag_lab[sl] == rp.label
        bar = barrier[sl] & region
        if not bar.any():
            continue
        core = region & ~bar
        cl, n = ndi.label(core)
        if n < 2:
            continue
        sizes = np.bincount(cl.ravel())
        sizes[0] = 0
        big = np.nonzero(sizes >= max(min_part_px, min_part_frac * rp.area))[0]
        if big.size < 2:
            continue
        markers = np.where(np.isin(cl, big), cl, 0)
        _, (iy, ix) = ndi.distance_transform_edt(markers == 0, return_indices=True)
        assign = markers[iy, ix]
        sub = out[sl]
        sub[bar] = 0
        for j, b in enumerate(big):
            sel = core & (assign == b)
            if j == 0:
                sub[sel] = rp.label
            else:
                sub[sel] = nxt
                nxt += 1
        n_split += 1
    return out, n_split


def trim_protrusions(
    labels: np.ndarray, *, frac: float = 0.10, max_radius: int = 25, min_solidity: float = 0.92
) -> tuple[np.ndarray, int]:
    """Cut thin appendages (e.g. a fragment leaking into the fines bed) while keeping corners.

    Each non-convex fragment is opened with a disc of radius ``frac`` x its minor axis, then grown
    back by the same radius inside its original outline: protrusions narrower than the disc and
    longer than its radius are removed (left unassigned), compact rock outlines are unchanged.
    """
    from skimage.measure import regionprops

    out = labels.copy()
    frag_lab = np.where(out == VOID, 0, out).astype(np.int64)
    trimmed = 0
    for rp in regionprops(frag_lab):
        if rp.solidity >= min_solidity:
            continue
        r = int(min(max_radius, round(frac * rp.axis_minor_length)))
        if r < 2:
            continue
        y0, x0, y1, x1 = rp.bbox
        pad = r + 1
        sub = np.zeros((y1 - y0 + 2 * pad, x1 - x0 + 2 * pad), np.uint8)
        sub[pad:-pad, pad:-pad] = rp.image
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        core = cv2.morphologyEx(sub, cv2.MORPH_OPEN, k)
        if not core.any():
            continue
        keep = (cv2.dilate(core, k) & sub)[pad:-pad, pad:-pad].astype(bool)
        drop = rp.image & ~keep
        if drop.any():
            view = out[y0:y1, x0:x1]
            view[drop] = 0
            trimmed += 1
    return out, trimmed


def remove_small(labels: np.ndarray, min_minor_px: float) -> tuple[np.ndarray, int]:
    """Fragments whose minor axis is below ``min_minor_px`` become unassigned solid (label 0)."""
    from skimage.measure import regionprops

    out = labels.copy()
    frag_lab = np.where(out == VOID, 0, out)
    removed = 0
    for rp in regionprops(frag_lab.astype(np.int64)):
        if rp.area < 5 or rp.axis_minor_length < min_minor_px:
            out[tuple(rp.coords.T)] = 0
            removed += 1
    return out, removed


def paint_candidates(
    candidates: list[tuple[int, int, np.ndarray, float]],
    shape: tuple[int, int],
    roi: np.ndarray,
    *,
    min_keep_frac: float = 0.6,
    max_area_px: float | None = None,
    min_area_px: float = 0,
    start_label: int = 1,
    labels: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Paint candidate masks (y0, x0, local_mask, score) best-first; skip mostly-duplicated ones."""
    out = np.zeros(shape, np.uint32) if labels is None else labels
    nxt = start_label
    kept = 0
    for y0, x0, m, _score in sorted(candidates, key=lambda c: -c[3]):
        h, w = m.shape
        sub_roi = roi[y0 : y0 + h, x0 : x0 + w]
        mm = m & sub_roi
        area = int(mm.sum())
        if area <= min_area_px or (max_area_px is not None and area > max_area_px):
            continue
        sub = out[y0 : y0 + h, x0 : x0 + w]
        free = mm & (sub == 0)
        if free.sum() < min_keep_frac * area:
            continue
        sub[free] = nxt
        nxt += 1
        kept += 1
    return out, kept


def fill_fragment_holes(labels: np.ndarray, max_hole_frac: float = 0.2) -> np.ndarray:
    """Fill small enclosed holes (label 0 or VOID) inside fragments."""
    from skimage.measure import regionprops

    out = labels.copy()
    frag_lab = np.where(out == VOID, 0, out).astype(np.int64)
    for rp in regionprops(frag_lab):
        sl = rp.slice
        region = frag_lab[sl] == rp.label
        filled = ndi.binary_fill_holes(region)
        holes = filled & ~region
        if holes.any() and holes.sum() <= max_hole_frac * region.sum():
            sub = out[sl]
            sub[holes & ((sub == 0) | (sub == VOID))] = rp.label
    return out


@dataclass
class Tile:
    x0: int
    y0: int
    x1: int
    y1: int
    cx0: int
    cy0: int
    cx1: int
    cy1: int
    zoom: float

    def owns(self, x: float, y: float) -> bool:
        return self.cx0 <= x < self.cx1 and self.cy0 <= y < self.cy1


def band_tiles(
    roi: np.ndarray,
    k_at_row: Callable[[float], float],
    *,
    target_side: int = 1024,
    min_obj_m: float = 0.05,
    obj_px_target: float = 24.0,
    zoom_range: tuple[float, float] = (0.5, 2.5),
    overlap: float = 0.15,
    band_ratio: float = 1.6,
) -> list[Tile]:
    rows = np.nonzero(roi.any(axis=1))[0]
    cols = np.nonzero(roi.any(axis=0))[0]
    if rows.size == 0:
        return []
    h, w = roi.shape
    ry0, ry1 = int(rows[0]), int(rows[-1]) + 1
    rx0, rx1 = int(cols[0]), int(cols[-1]) + 1

    # bands of similar scale (k may grow or shrink downwards)
    bands: list[tuple[int, int]] = []
    y = ry0
    while y < ry1:
        k0 = max(k_at_row(y), 1e-6)
        y_end = y + 1
        while y_end < ry1:
            k1 = max(k_at_row(y_end), 1e-6)
            if max(k1 / k0, k0 / k1) >= band_ratio:
                break
            y_end += 1
        bands.append((y, y_end))
        y = y_end

    tiles: list[Tile] = []
    for by0, by1 in bands:
        k_mid = max(k_at_row(0.5 * (by0 + by1)), 1e-6)
        zoom = float(np.clip(obj_px_target / (min_obj_m * k_mid), *zoom_range))
        side = target_side / zoom  # tile side in working pixels
        pad = int(round(overlap * side))
        core_side = max(16.0, side - 2 * pad)
        n_rows = max(1, math.ceil((by1 - by0) / core_side))
        n_cols = max(1, math.ceil((rx1 - rx0) / core_side))
        hb = (by1 - by0) / n_rows
        wb = (rx1 - rx0) / n_cols
        for i in range(n_rows):
            for j in range(n_cols):
                cy0, cy1 = int(round(by0 + i * hb)), int(round(by0 + (i + 1) * hb))
                cx0, cx1 = int(round(rx0 + j * wb)), int(round(rx0 + (j + 1) * wb))
                x0, x1 = _square_span(cx0 - pad, cx1 + pad, cy1 - cy0 + 2 * pad, w)
                y0, y1 = _square_span(cy0 - pad, cy1 + pad, cx1 - cx0 + 2 * pad, h)
                z = min(zoom, target_side / max(x1 - x0, y1 - y0))
                tiles.append(Tile(x0, y0, x1, y1, cx0, cy0, cx1, cy1, float(z)))
    return tiles


def _square_span(a: int, b: int, other: int, limit: int) -> tuple[int, int]:
    """Grow [a, b) symmetrically to at least ``other`` long (square tiles: SAM 2 squashes the
    input to 1024x1024), then clip into [0, limit) by shifting before cropping."""
    need = max(b - a, other)
    if need >= limit:
        return 0, limit
    mid = 0.5 * (a + b)
    a2 = int(round(mid - need / 2))
    a2 = min(max(0, a2), limit - need)
    return a2, a2 + need


RADII = (1, 2, 3, 4, 6, 8, 11, 15, 20, 27, 36)


def preprocess_gray(rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(lab[..., 0])
    return cv2.GaussianBlur(gray, (0, 0), 0.8)


def gap_tophat(gray: np.ndarray, k_map: np.ndarray, gap_width_m: float) -> np.ndarray:
    """Black top-hat with a per-pixel radius ~ half the expected gap width in pixels."""
    target = np.clip(gap_width_m * k_map / 2.0, RADII[0], RADII[-1])
    log_r = np.log(np.array(RADII, np.float32))
    idx = np.abs(np.log(target)[..., None] - log_r).argmin(axis=-1)
    out = np.zeros(gray.shape, np.float32)
    g = gray.astype(np.float32)
    h = gray.shape[0]
    for i, r in enumerate(RADII):
        rows = np.nonzero((idx == i).any(axis=1))[0]
        if rows.size == 0:
            continue
        y0, y1 = max(0, rows[0] - 2 * r), min(h, rows[-1] + 2 * r + 1)
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        th = cv2.morphologyEx(g[y0:y1], cv2.MORPH_BLACKHAT, se)
        sel = idx[y0:y1] == i
        out[y0:y1][sel] = th[sel]
    return out


def gap_and_void_masks(
    gray: np.ndarray, roi: np.ndarray, k_map: np.ndarray, p: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return (gap mask, void mask, normalised gap strength, threshold).

    Hysteresis: weak dark-gap pixels are kept only when connected to strong ones (deep shadows),
    and isolated dark specks shorter than a few local gap widths are texture, not gaps.
    """
    th = gap_tophat(gray, k_map, p["gap_width_m"])
    vals = th[roi]
    t = float(max(threshold_otsu(vals) if vals.size > 100 else 10.0, p["min_gap_contrast"]))
    dark_level = float(np.percentile(gray[roi], p["dark_percentile"])) if roi.any() else 0.0
    strong = ((th > p["strong_factor"] * t) | (gray < dark_level)) & roi
    cand = ((th > t) | strong) & roi
    n, lab, stats, cents = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    has_strong = np.zeros(n, bool)
    has_strong[np.unique(lab[strong])] = True
    h, w = gray.shape
    cx = np.clip(np.round(cents[:, 0]).astype(int), 0, w - 1)
    cy = np.clip(np.round(cents[:, 1]).astype(int), 0, h - 1)
    gap_px = p["gap_width_m"] * k_map[cy, cx]
    min_len = np.maximum(2.0 * p["min_fragment_px"], p["min_gap_length_factor"] * gap_px)
    length = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    keep = has_strong & (length >= min_len)
    keep[0] = False
    gap = keep[lab]
    void_level = float(np.percentile(gray[roi], p["void_percentile"])) if roi.any() else 0.0
    if p.get("void_otsu", False) and np.count_nonzero(gap) > 100:
        # gap pixels hold two populations: deep shadow (void) and the dimmer rims and dark texture around it.
        # A fixed percentile of the whole area caps the void share whatever the pile; Otsu adapts to it.
        void_level = max(void_level, float(threshold_otsu(gray[gap])))
    void = gap & (gray < void_level)
    return gap, void, th / t, t


def ratio_markers(dist: np.ndarray, split_ratio: float, min_peak: float) -> np.ndarray:
    """Scale-free watershed markers: two maxima stay separate only when the saddle between them is
    lower than peak / ``split_ratio`` (h-maxima of the log distance)."""
    from skimage.morphology import h_maxima

    q = np.round(np.log(dist + 0.5) * 100.0).astype(np.int32)
    q -= q.min()
    hm = h_maxima(q, max(1, int(round(100.0 * np.log(split_ratio))))).astype(bool)
    hm &= dist >= min_peak
    markers, _ = ndi.label(hm, structure=np.ones((3, 3)))
    return markers.astype(np.int32)


@register
class ClassicalEngine(Engine):
    name = "classical"
    label = "Classical (dark-gap watershed)"
    description = "Fast, CPU-only. Finds dark gaps between rocks and splits touching rocks by watershed."
    default_params = {
        "min_fragment_px": 12,  # N_min: smallest resolvable minor axis, px
        "gap_width_m": 0.06,  # expected width of the dark gap between rocks
        "min_gap_contrast": 8.0,  # grey levels; floor for the top-hat threshold
        "strong_factor": 1.8,  # hysteresis: strong gaps = top-hat above this x threshold
        "dark_percentile": 6.0,  # darkest pixels always count as (strong) gap
        "void_percentile": 10.0,  # gap pixels darker than this percentile of the area are void (a floor)
        # also take the darker of the two grey-level populations within the gaps as void. It finds void better
        # (synthetic piles), but only engines that outline rocks well gain from it: here, where fines beds merge
        # into large blobs, the extra void only pushes P50 further up
        "void_otsu": False,
        "min_gap_length_factor": 2.0,  # isolated dark marks shorter than this x gap width are texture
        "split_ratio": 1.5,  # split touching rocks when peak/saddle of the distance map >= this
        "merge_max_support": 0.55,
        "merge_min_solidity": 0.86,
        "trim_frac": 0.10,  # cut appendages narrower than this x the fragment minor axis (0 = off)
    }

    def segment(self, rgb, roi_mask, k_map, params=None, progress: ProgressFn | None = None):
        p = self.params(params)
        progress = progress or _noop
        timer = Timer()
        roi = roi_mask.astype(bool)
        n_min = float(p["min_fragment_px"])

        gray = preprocess_gray(rgb)
        gap, void, strength, t = gap_and_void_masks(gray, roi, k_map, p)
        timer.mark("gaps")
        progress(0.3, "Gaps between rocks found")

        solid = roi & ~gap
        solid = cv2.morphologyEx(solid.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(
            bool
        )
        dist = cv2.distanceTransform(solid.astype(np.uint8), cv2.DIST_L2, 5)
        dist = cv2.GaussianBlur(dist, (0, 0), 1.0)
        markers = ratio_markers(dist, p["split_ratio"], n_min / 4)
        n_markers = int(markers.max())
        labels = watershed(-dist, markers, mask=solid).astype(np.uint32)
        timer.mark("watershed")
        progress(0.7, "Rocks split by watershed")

        labels, merged = merge_unsupported_boundaries(
            labels, strength, max_support=p["merge_max_support"], min_solidity=p["merge_min_solidity"]
        )
        labels = fill_fragment_holes(labels)
        trimmed = 0
        if p["trim_frac"]:
            labels, trimmed = trim_protrusions(labels, frac=p["trim_frac"])
        labels, removed = remove_small(labels, n_min)
        labels[void & (labels == 0)] = VOID
        labels[~roi] = 0
        labels = relabel_sequential(labels)
        timer.mark("cleanup")
        progress(1.0, "Done")
        return SegmentationResult(
            labels=labels,
            engine=self.name,
            params=p,
            timings=timer.total(),
            meta={
                "gap_threshold": t,
                "markers": n_markers,
                "merged": merged,
                "trimmed": trimmed,
                "removed_small": removed,
            },
            gap_strength=strength.astype(np.float32),
            gap_mask=gap,
        )
