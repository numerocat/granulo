"""Measuring fragments in metres under the scale field, and the sampling (edge and resolution) weights."""

from __future__ import annotations

from dataclasses import dataclass, fields

import cv2
import numpy as np
from scipy import ndimage as ndi

from .segment import VOID

SIZE_METRICS: dict[str, str] = {
    "minor": "Ellipse minor axis (close to the sieve size)",
    "ecd": "Equivalent circle diameter",
    "feret_min": "Minimum Feret width",
    "feret_max": "Maximum Feret diameter",
    "major": "Ellipse major axis",
}


@dataclass
class FragmentTable:
    """Per-fragment measurements (one entry per fragment label, ascending)."""

    ids: np.ndarray  # int64 labels
    area_px: np.ndarray
    area_m2: np.ndarray
    cx: np.ndarray  # centroid, working px
    cy: np.ndarray
    k_eff: np.ndarray  # px/m
    major_m: np.ndarray
    minor_m: np.ndarray
    ecd_m: np.ndarray
    feret_min_m: np.ndarray
    feret_max_m: np.ndarray
    orientation_deg: np.ndarray  # major axis, degrees from +x, counter-clockwise in image (y down)
    solidity: np.ndarray
    radius_m: np.ndarray  # bounding radius about the centroid
    touches_edge: np.ndarray  # bool: touches the ROI boundary / an exclusion / the image border
    minor_c_m: np.ndarray  # completed minor axis: = minor_m, or estimated for fragments cut by the edge
    major_c_m: np.ndarray  # completed major axis

    def __len__(self) -> int:
        return int(self.ids.size)

    def size(self, metric: str = "minor", completed: bool = False) -> np.ndarray:
        """Size per fragment. ``completed`` estimates the full size of fragments cut by the edge
        (their visible size is only a lower bound)."""
        try:
            v = {
                "minor": self.minor_m,
                "ecd": self.ecd_m,
                "feret_min": self.feret_min_m,
                "feret_max": self.feret_max_m,
                "major": self.major_m,
            }[metric]
        except KeyError as exc:
            raise ValueError(
                f"Unknown size metric '{metric}'. Use one of: {', '.join(SIZE_METRICS)}"
            ) from exc
        if not completed:
            return v
        if metric in ("major", "feret_max"):
            f = self.major_c_m / np.maximum(self.major_m, 1e-12)
        elif metric == "ecd":
            f = np.sqrt(self.major_c_m * self.minor_c_m / np.maximum(self.major_m * self.minor_m, 1e-24))
        else:
            f = self.minor_c_m / np.maximum(self.minor_m, 1e-12)
        return v * np.maximum(f, 1.0)

    def volume_m3(self) -> np.ndarray:
        """Ellipsoid volume with the third axis equal to the minor axis."""
        return np.pi / 6.0 * self.major_m * self.minor_m * self.minor_m

    def subset(self, mask: np.ndarray) -> FragmentTable:
        return FragmentTable(**{f.name: getattr(self, f.name)[mask] for f in fields(self)})

    def to_rows(self) -> list[dict]:
        cols = {f.name: getattr(self, f.name) for f in fields(self)}
        out = []
        for i in range(len(self)):
            row = {}
            for k, v in cols.items():
                x = v[i]
                row[k] = bool(x) if v.dtype == bool else (int(x) if k in ("ids", "area_px") else float(x))
            row["id"] = row.pop("ids")
            out.append(row)
        return out

    @classmethod
    def empty(cls) -> FragmentTable:
        z = np.zeros(0)
        kw = {f.name: z for f in fields(cls)}
        kw["ids"] = np.zeros(0, np.int64)
        kw["touches_edge"] = np.zeros(0, bool)
        return cls(**kw)


def _contour_ellipse(pts_xy: np.ndarray, x0: int, y0: int, h: int, w: int, cut_zone: np.ndarray | None):
    """Ellipse (minor, major) in px fitted to a fragment's contour, using only the points that are
    not on the analysis-area boundary when ``cut_zone`` is given."""
    patch = np.zeros((h, w), np.uint8)
    patch[pts_xy[:, 1] - y0, pts_xy[:, 0] - x0] = 1
    cs, _ = cv2.findContours(patch, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea).reshape(-1, 2) + [x0, y0]
    if cut_zone is not None:
        free = ~cut_zone[c[:, 1], c[:, 0]]
        if free.sum() < 8 or free.mean() < 0.3:
            return None
        c = c[free]
    if c.shape[0] < 6:
        return None
    try:
        _, (a1, a2), _ = cv2.fitEllipseDirect(c.astype(np.float32))
    except cv2.error:
        return None
    if not (np.isfinite(a1) and np.isfinite(a2)) or min(a1, a2) <= 0:
        return None
    return min(a1, a2), max(a1, a2)


def complete_cut_sizes(
    groups: list[np.ndarray],
    touches: np.ndarray,
    area_px: np.ndarray,
    minor_px: np.ndarray,
    major_px: np.ndarray,
    fmax_px: np.ndarray,
    cut_zone: np.ndarray,
    max_calib: int = 300,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate the full axes (px) of fragments cut by the area boundary.

    An ellipse is fitted to the uncut part of the contour; its axes are scaled by the per-photo ratio
    between moment axes and contour-fit axes of whole fragments, and kept between the visible axes
    and the visible maximum Feret diameter.
    """
    minor_c, major_c = minor_px.copy(), major_px.copy()
    cut = np.nonzero(touches)[0]
    if cut.size == 0:
        return minor_c, major_c
    whole = np.nonzero(~touches & (area_px > 200))[0]
    if whole.size > max_calib:
        whole = whole[np.linspace(0, whole.size - 1, max_calib).astype(int)]
    ratios = []
    for i in whole:
        g = groups[i]
        x0, y0 = g[:, 0].min() - 1, g[:, 1].min() - 1
        r = _contour_ellipse(g, x0, y0, g[:, 1].max() - y0 + 2, g[:, 0].max() - x0 + 2, None)
        if r is not None:
            ratios.append(minor_px[i] / r[0])
    ratio = float(np.median(ratios)) if len(ratios) >= 10 else 1.04
    for i in cut:
        g = groups[i]
        x0, y0 = g[:, 0].min() - 1, g[:, 1].min() - 1
        r = _contour_ellipse(g, x0, y0, g[:, 1].max() - y0 + 2, g[:, 0].max() - x0 + 2, cut_zone)
        if r is None:
            continue
        minor_c[i] = float(np.clip(ratio * r[0], minor_px[i], max(minor_px[i], fmax_px[i])))
        major_c[i] = float(np.clip(ratio * r[1], major_px[i], max(major_px[i], 3.0 * fmax_px[i])))
    return minor_c, np.maximum(major_c, minor_c)


@dataclass
class AreaSummary:
    roi_m2: float
    solid_m2: float  # ROI minus voids
    void_m2: float
    fragments_m2: float  # segmented fragments
    unresolved_m2: float  # solid but not segmented (fines below resolution, missed rock)
    roi_px: int


def _hull_metrics(pts: np.ndarray) -> tuple[float, float, float]:
    """(min Feret width, max Feret diameter, hull area) in px for a set of pixel centres,
    including the pixel footprint."""
    if pts.shape[0] < 3:
        ext = pts.max(0) - pts.min(0) if pts.shape[0] else np.zeros(2)
        return 1.0, float(np.hypot(*ext)) + 1.0, float(pts.shape[0])
    hull = cv2.convexHull(pts.astype(np.int32)).reshape(-1, 2).astype(np.float64)
    if hull.shape[0] < 3:
        ext = hull.max(0) - hull.min(0)
        return 1.0, float(np.hypot(*ext)) + 1.0, float(pts.shape[0])
    diff = hull[:, None, :] - hull[None, :, :]
    dmax = float(np.sqrt((diff**2).sum(-1).max()))
    e = np.roll(hull, -1, axis=0) - hull
    nrm = np.hypot(e[:, 0], e[:, 1])
    ok = nrm > 0
    nv = np.stack([-e[ok, 1], e[ok, 0]], 1) / nrm[ok, None]
    proj = hull @ nv.T
    wmin = float((proj.max(0) - proj.min(0)).min())
    area = float(cv2.contourArea(hull.astype(np.float32)))
    perim = float(cv2.arcLength(hull.astype(np.float32), True))
    return wmin + 1.0, dmax + 1.0, area + 0.5 * perim + 1.0


def _cut_zone(roi: np.ndarray) -> np.ndarray:
    """Pixels adjacent to the outside of the ROI (a fragment's contour there is cut, not real)."""
    padded = np.pad(roi.astype(bool), 1, constant_values=False)
    outside = cv2.dilate((~padded).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    return outside[1:-1, 1:-1]


def edge_zone(roi: np.ndarray) -> np.ndarray:
    """ROI pixels with an 8-neighbour outside the ROI (image border counts as outside)."""
    padded = np.pad(roi.astype(bool), 1, constant_values=False)
    inner = ndi.binary_erosion(padded, structure=np.ones((3, 3), bool))[1:-1, 1:-1]
    return roi.astype(bool) & ~inner


def measure_fragments(labels: np.ndarray, roi: np.ndarray, k_map: np.ndarray) -> FragmentTable:
    roi = roi.astype(bool)
    frag = (labels > 0) & (labels != VOID) & roi
    yy, xx = np.nonzero(frag)
    if yy.size == 0:
        return FragmentTable.empty()
    lab = labels[yy, xx].astype(np.int64)
    ids, inv = np.unique(lab, return_inverse=True)
    n = np.bincount(inv).astype(np.float64)
    kk = k_map[yy, xx].astype(np.float64)
    area_m2 = np.bincount(inv, weights=1.0 / kk**2)
    xf, yf = xx.astype(np.float64), yy.astype(np.float64)
    cx = np.bincount(inv, weights=xf) / n
    cy = np.bincount(inv, weights=yf) / n
    dx, dy = xf - cx[inv], yf - cy[inv]
    sxx = np.bincount(inv, weights=dx * dx) / n + 1.0 / 12.0
    syy = np.bincount(inv, weights=dy * dy) / n + 1.0 / 12.0
    sxy = np.bincount(inv, weights=dx * dy) / n
    tr, det = sxx + syy, sxx * syy - sxy**2
    disc = np.sqrt(np.maximum(tr**2 / 4.0 - det, 0.0))
    l1, l2 = tr / 2.0 + disc, np.maximum(tr / 2.0 - disc, 1e-12)
    major_px, minor_px = 4.0 * np.sqrt(l1), 4.0 * np.sqrt(l2)
    orientation = np.degrees(0.5 * np.arctan2(-2.0 * sxy, sxx - syy))
    r2max = np.zeros(ids.size)
    np.maximum.at(r2max, inv, dx * dx + dy * dy)
    radius_px = np.sqrt(r2max) + 0.5
    k_eff = np.sqrt(n / area_m2)

    ez = edge_zone(roi)
    touches = np.bincount(inv, weights=ez[yy, xx].astype(np.float64)) > 0

    order = np.argsort(inv, kind="stable")
    pts = np.column_stack([xx, yy])[order]
    splits = np.cumsum(np.bincount(inv))[:-1]
    groups = np.split(pts, splits)
    fmin = np.empty(ids.size)
    fmax = np.empty(ids.size)
    hull_area = np.empty(ids.size)
    for i, g in enumerate(groups):
        fmin[i], fmax[i], hull_area[i] = _hull_metrics(g)
    # cut fragments: pad the image so contours never leave the array
    minor_c_px, major_c_px = complete_cut_sizes(groups, touches, n, minor_px, major_px, fmax, _cut_zone(roi))

    return FragmentTable(
        ids=ids,
        area_px=n.astype(np.int64),
        area_m2=area_m2,
        cx=cx,
        cy=cy,
        k_eff=k_eff,
        major_m=major_px / k_eff,
        minor_m=minor_px / k_eff,
        ecd_m=2.0 * np.sqrt(area_m2 / np.pi),
        feret_min_m=fmin / k_eff,
        feret_max_m=fmax / k_eff,
        orientation_deg=orientation,
        solidity=np.clip(n / np.maximum(hull_area, 1.0), 0.0, 1.0),
        radius_m=radius_px / k_eff,
        touches_edge=touches,
        minor_c_m=minor_c_px / k_eff,
        major_c_m=major_c_px / k_eff,
    )


def area_summary(labels: np.ndarray, roi: np.ndarray, k_map: np.ndarray) -> AreaSummary:
    roi = roi.astype(bool)
    inv_k2 = 1.0 / k_map.astype(np.float64) ** 2
    void = (labels == VOID) & roi
    frag = (labels > 0) & (labels != VOID) & roi
    unres = (labels == 0) & roi
    roi_m2 = float(inv_k2[roi].sum())
    void_m2 = float(inv_k2[void].sum())
    return AreaSummary(
        roi_m2=roi_m2,
        solid_m2=roi_m2 - void_m2,
        void_m2=void_m2,
        fragments_m2=float(inv_k2[frag].sum()),
        unresolved_m2=float(inv_k2[unres].sum()),
        roi_px=int(roi.sum()),
    )


def _frac_index(edges: np.ndarray, v) -> np.ndarray:
    return np.interp(np.asarray(v, float), edges, np.arange(edges.size, dtype=float))


@dataclass
class AdmissibleGrid:
    c_edges: np.ndarray  # (n+1,) clearance edges [m]
    k_edges: np.ndarray  # (n+1,) scale edges [px/m]
    cum: np.ndarray  # (n+1, n+1): sum of k^-2 over ROI pixels with c >= c_edges[i] and k >= k_edges[j]
    solid_cum: np.ndarray  # (n+1,): sum of k^-2 over non-void ROI pixels with k >= k_edges[j]
    roi_m2: float

    def area(self, radius_m, k_min) -> np.ndarray:
        """A_adm(R, k_min) by bilinear interpolation of the cumulative table."""
        r = np.asarray(radius_m, float)
        km = np.asarray(k_min, float)
        r, km = np.broadcast_arrays(r, km)
        n = self.c_edges.size - 1
        fi = _frac_index(self.c_edges, r)
        fj = _frac_index(self.k_edges, km)
        i0 = np.clip(np.floor(fi).astype(int), 0, n - 1)
        j0 = np.clip(np.floor(fj).astype(int), 0, n - 1)
        ti, tj = fi - i0, fj - j0
        c = self.cum
        a = (
            c[i0, j0] * (1 - ti) * (1 - tj)
            + c[i0 + 1, j0] * ti * (1 - tj)
            + c[i0, j0 + 1] * (1 - ti) * tj
            + c[i0 + 1, j0 + 1] * ti * tj
        )
        a = np.where((r > self.c_edges[-1]) | (km > self.k_edges[-1]), 0.0, a)
        return np.maximum(a, 0.0)

    def region_area(self, k_min) -> np.ndarray:
        """Area of R = {ROI pixels with k >= k_min} (voids included)."""
        return self.area(np.zeros_like(np.asarray(k_min, float)), k_min)

    def solid_area(self, k_min) -> np.ndarray:
        km = np.asarray(k_min, float)
        fj = _frac_index(self.k_edges, km)
        n = self.k_edges.size - 1
        j0 = np.clip(np.floor(fj).astype(int), 0, n - 1)
        tj = fj - j0
        s = self.solid_cum[j0] * (1 - tj) + self.solid_cum[j0 + 1] * tj
        return np.where(km > self.k_edges[-1], 0.0, np.maximum(s, 0.0))


def clearance_px(roi: np.ndarray) -> np.ndarray:
    """Euclidean distance (px) from each ROI pixel to the nearest pixel outside the ROI or image."""
    padded = np.pad(roi.astype(np.uint8), 1, constant_values=0)
    return cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]


def admissible_grid(
    roi: np.ndarray, k_map: np.ndarray, void: np.ndarray | None = None, n_bins: int = 256
) -> AdmissibleGrid:
    roi = roi.astype(bool)
    if not roi.any():
        z = np.zeros(n_bins + 1)
        return AdmissibleGrid(
            np.linspace(0, 1, n_bins + 1),
            np.linspace(1, 2, n_bins + 1),
            np.zeros((n_bins + 1, n_bins + 1)),
            z,
            0.0,
        )
    k = k_map[roi].astype(np.float64)
    c = clearance_px(roi)[roi].astype(np.float64) / k
    wts = 1.0 / k**2
    c_edges = np.linspace(0.0, c.max() * (1 + 1e-9) + 1e-12, n_bins + 1)
    k_edges = np.linspace(k.min() * (1 - 1e-9), k.max() * (1 + 1e-9) + 1e-12, n_bins + 1)
    h, _, _ = np.histogram2d(c, k, bins=[c_edges, k_edges], weights=wts)
    cum = np.zeros((n_bins + 1, n_bins + 1))
    cum[:n_bins, :n_bins] = h[::-1, ::-1].cumsum(0).cumsum(1)[::-1, ::-1]
    solid = np.ones_like(k, bool) if void is None else ~void[roi]
    hs, _ = np.histogram(k[solid], bins=k_edges, weights=wts[solid])
    solid_cum = np.zeros(n_bins + 1)
    solid_cum[:n_bins] = hs[::-1].cumsum()[::-1]
    return AdmissibleGrid(c_edges, k_edges, cum, solid_cum, float(wts.sum()))


def ht_weights(
    frags: FragmentTable, grid: AdmissibleGrid, *, n_min_px: float, w_max: float = 4.0
) -> np.ndarray:
    """Horvitz-Thompson weights; fragments touching the ROI boundary get 0 (not seen whole)."""
    if len(frags) == 0:
        return np.zeros(0)
    a_adm = grid.area(frags.radius_m, n_min_px / np.maximum(frags.minor_m, 1e-12))
    w = np.where(a_adm > 0, grid.roi_m2 / np.maximum(a_adm, 1e-30), w_max)
    w = np.clip(w, 1.0, w_max)
    return np.where(frags.touches_edge, 0.0, w)
