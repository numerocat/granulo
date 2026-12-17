"""Synthetic muckpile photos with a known size distribution, two scale spheres and perspective.

Rocks are camera-facing irregular polygons: a real rock is 3-D, so its outline is not foreshortened
the way a flat patch on the ground would be. They are packed by random sequential addition, largest
first, with centres spread uniformly over *real* area. Each rock's metric size is its moment-ellipse
minor axis, so the ground truth uses the same definition the app measures. Between rocks lies a
granular fines bed; each rock casts a soft shadow, and deep shadow counts as void.

The scale grows linearly down the image, k(y) = k_top + (k_bottom - k_top)*y/(H - 1), as for a level
camera looking at an inclined pile face.

"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .psd import SIEVES
from .segment import VOID

SPHERE_RGB = np.array([232, 36, 168], np.float32)  # fluorescent magenta


@dataclass
class SynthPile:
    rgb: np.ndarray
    labels: np.ndarray  # uint32: fragments 1...N, VOID = deep shadow, 0 = fines bed
    sizes_m: dict[int, float]  # metric minor axis per label
    k_top: float
    k_bottom: float
    spheres: list[dict]  # x, y, diameter_m, diameter_px
    truth_sizes: np.ndarray
    truth_passing: np.ndarray

    def k_map(self) -> np.ndarray:
        h, w = self.labels.shape
        k = self.k_top + (self.k_bottom - self.k_top) * np.arange(h, dtype=np.float64) / (h - 1)
        return np.broadcast_to(k[:, None], (h, w)).astype(np.float32)

    def truth_at(self, q: float) -> float:
        return float(np.exp(np.interp(q, self.truth_passing, np.log(self.truth_sizes))))

    def sphere_mask(self, margin: float = 0.35) -> np.ndarray:
        m = np.zeros(self.labels.shape, np.uint8)
        for s in self.spheres:
            r = max(1, round(s["diameter_px"] * (0.5 + margin)))
            cv2.circle(m, (round(s["x"]), round(s["y"])), r, 1, -1)
        return m.astype(bool)


def _poly_moments(p: np.ndarray) -> tuple[float, float]:
    """(area, minor axis of the moment ellipse) of a simple polygon."""
    x, y = p[:, 0], p[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    c = x * y1 - x1 * y
    a = c.sum() / 2.0
    cx = ((x + x1) * c).sum() / (6 * a)
    cy = ((y + y1) * c).sum() / (6 * a)
    ixx = ((x * x + x * x1 + x1 * x1) * c).sum() / 12.0 / a - cx * cx
    iyy = ((y * y + y * y1 + y1 * y1) * c).sum() / 12.0 / a - cy * cy
    ixy = ((x * y1 + 2 * x * y + 2 * x1 * y1 + x1 * y) * c).sum() / 24.0 / a - cx * cy
    tr, det = ixx + iyy, ixx * iyy - ixy * ixy
    l2 = tr / 2 - np.sqrt(max(tr * tr / 4 - det, 0.0))
    return abs(a), 4.0 * np.sqrt(max(l2, 1e-12))


def _rock_shape(rng: np.random.Generator) -> np.ndarray:
    n = int(rng.integers(6, 12))
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False) + rng.uniform(-0.3, 0.3, n) * (2 * np.pi / n)
    r = np.clip(1 + rng.normal(0, 0.12, n), 0.75, 1.3)
    p = np.stack([r * np.cos(ang), r * np.sin(ang)], 1)
    p[:, 0] *= rng.uniform(1.0, 1.8)  # elongation
    t = rng.uniform(0, np.pi)
    rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return p @ rot.T


def _rr_number_sampler(xc: float, n: float, x_lo: float, x_hi: float):
    """Sizes whose AREA-weighted distribution is Rosin-Rammler(xc, n) on [x_lo, x_hi]."""
    xs = np.geomspace(x_lo, x_hi, 4000)
    f_area = (n / xc) * (xs / xc) ** (n - 1) * np.exp(-((xs / xc) ** n))
    f_num = f_area / xs**2
    cdf = np.concatenate([[0], np.cumsum(0.5 * (f_num[1:] + f_num[:-1]) * np.diff(xs))])
    cdf /= cdf[-1]
    return lambda u: np.interp(u, cdf, xs)


def _noise(rng, shape, sigma):
    z = rng.normal(0, 1, shape).astype(np.float32)
    z = cv2.GaussianBlur(z, (0, 0), sigma)
    return z / (z.std() + 1e-6)


def make_pile(
    width: int = 1600,
    height: int = 1200,
    *,
    k_top: float = 150.0,
    k_bottom: float = 700.0,
    xc: float = 0.35,
    n: float = 1.2,
    x_cut: float = 0.03,
    gap_m: float = 0.012,
    sphere_d: float = 0.25,
    seed: int = 0,
    max_tries: int = 25,
) -> SynthPile:
    rng = np.random.default_rng(seed)
    h, w = height, width
    k_row = k_top + (k_bottom - k_top) * np.arange(h) / (h - 1)
    real_px = 1.0 / k_row**2
    total_area = float(real_px.sum() * w)

    x_hi = xc * (-np.log(1 - 0.997)) ** (1 / n)
    sampler = _rr_number_sampler(xc, n, x_cut, x_hi)
    frac_above_cut = np.exp(-((x_cut / xc) ** n))
    sizes = []
    covered = 0.0
    while covered < 1.05 * frac_above_cut * total_area:
        s = float(sampler(rng.uniform()))
        sizes.append(s)
        covered += 0.85 * s * s * 1.3  # ~area of a polygon with this minor axis
    sizes = np.sort(np.array(sizes))[::-1]

    row_cdf = np.cumsum(real_px) / real_px.sum()
    occupied = np.zeros((h, w), np.uint8)
    labels = np.zeros((h, w), np.uint32)
    shadow_u8 = np.zeros((h, w), np.uint8)
    tone = {}
    sizes_m: dict[int, float] = {}
    nxt = 1
    for d in sizes:
        shape = _rock_shape(rng)
        _, minor_unit = _poly_moments(shape)
        for _ in range(max_tries):
            cy = float(min(h - 1, np.searchsorted(row_cdf, rng.uniform())) + rng.uniform(-0.5, 0.5))
            kc = k_top + (k_bottom - k_top) * cy / (h - 1)
            scale = d * kc / minor_unit
            pts = shape * scale
            ext = np.abs(pts).max() + 2
            cx = float(rng.uniform(-ext * 0.6, w + ext * 0.6))
            gp = pts + [cx, cy]
            x0, y0 = int(np.floor(gp[:, 0].min())) - 1, int(np.floor(gp[:, 1].min())) - 1
            x1, y1 = int(np.ceil(gp[:, 0].max())) + 2, int(np.ceil(gp[:, 1].max())) + 2
            cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
            if cx1 - cx0 < 2 or cy1 - cy0 < 2:
                continue
            patch = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.fillPoly(patch, [np.round((gp - [x0, y0]) * 16).astype(np.int32)], 1, cv2.LINE_8, shift=4)
            sub = patch[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0].astype(bool)
            if not sub.any() or np.any(occupied[cy0:cy1, cx0:cx1][sub]):
                continue
            labels[cy0:cy1, cx0:cx1][sub] = nxt
            g = max(1, int(round(gap_m * kc)))
            ring = cv2.dilate(patch, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1, 2 * g + 1)))
            occupied[cy0:cy1, cx0:cx1] |= ring[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0]
            sx, sy = 0.025 * kc, 0.035 * kc  # shadow cast down-right (light from the upper left)
            cv2.fillPoly(shadow_u8, [np.round((gp + [sx, sy]) * 16).astype(np.int32)], 1, cv2.LINE_8, shift=4)
            sizes_m[nxt] = float(d)
            tone[nxt] = (float(rng.uniform(115, 215)), rng.uniform(-6, 6, 3))
            nxt += 1
            break

    shadow = cv2.GaussianBlur(shadow_u8.astype(np.float32), (0, 0), 1.5)
    bed = labels == 0
    void = bed & (shadow >= 0.6)

    # ---- render -----------------------------------------------------------------------------
    img = np.zeros((h, w, 3), np.float32)
    fines = 128 + 14 * _noise(rng, (h, w), 1.0) + 10 * _noise(rng, (h, w), 3.0)
    img[:] = fines[..., None] * np.array([1.0, 0.98, 0.95], np.float32)
    img *= (1.0 - 0.72 * shadow)[..., None]
    tex = 9 * _noise(rng, (h, w), 1.2) + 6 * _noise(rng, (h, w), 4.0)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    lab_i = labels.astype(np.int64)
    nlab = nxt
    base = np.zeros((nlab, 3), np.float32)
    for i, (t, tint) in tone.items():
        base[i] = t + tint
    frag = labels > 0
    from scipy import ndimage as ndi

    ids = np.arange(1, nlab)
    cnt = np.maximum(ndi.sum(frag, lab_i, ids), 1)
    cxs = np.concatenate([[0], ndi.sum(xx, lab_i, ids) / cnt])
    cys = np.concatenate([[0], ndi.sum(yy, lab_i, ids) / cnt])
    kk = k_top + (k_bottom - k_top) * yy / (h - 1)
    dsz = np.zeros(nlab)
    for i, d in sizes_m.items():
        dsz[i] = d
    # lighting: brighter towards the upper-left of each rock
    rel = (-(xx - cxs[lab_i]) - (yy - cys[lab_i])) / np.maximum(dsz[lab_i] * kk, 1)
    shade = 1.0 + 0.35 * np.clip(rel, -0.6, 0.6)
    edge = cv2.distanceTransform(
        (frag & ~cv2.dilate((~frag).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)).astype(
            np.uint8
        ),
        cv2.DIST_L2,
        3,
    )
    rim = np.clip(edge / np.maximum(0.012 * kk, 1), 0, 1)
    rock = (base[lab_i] * (shade * (0.82 + 0.18 * rim))[..., None]) + tex[..., None]
    img[frag] = rock[frag]

    spheres = []
    for fx, fy in ((0.30, 0.76), (0.66, 0.36)):
        sy = fy * (h - 1)
        ks = k_top + (k_bottom - k_top) * sy / (h - 1)
        dpx = sphere_d * ks
        sx = fx * (w - 1)
        r = dpx / 2
        m = (xx - sx) ** 2 + (yy - sy) ** 2 <= r * r
        lit = 1.0 + 0.25 * np.clip((-(xx - sx) - (yy - sy)) / r, -1, 1)
        img[m] = SPHERE_RGB[None, :] * lit[m][:, None]
        spheres.append({"x": float(sx), "y": float(sy), "diameter_m": sphere_d, "diameter_px": float(dpx)})
        labels[m] = 0
        void[m] = False

    img = cv2.GaussianBlur(img, (0, 0), 0.6) + rng.normal(0, 2.5, img.shape).astype(np.float32)
    rgb = np.clip(img, 0, 255).astype(np.uint8)
    gt = labels.copy()
    gt[void] = VOID

    pile = SynthPile(rgb, gt, sizes_m, k_top, k_bottom, spheres, np.array([]), np.array([]))
    roi = ~pile.sphere_mask()
    ts, tp = truth_curve(gt, roi, pile.k_map(), sizes_m)
    pile.truth_sizes, pile.truth_passing = ts, tp
    return pile


def truth_curve(labels, roi, k_map, sizes_m, grid: np.ndarray | None = None):
    """Exact area-weighted passing curve of the solid (non-void) material inside ``roi``."""
    grid = np.geomspace(0.005, 5.0, 400) if grid is None else grid
    solid = roi & (labels != VOID)
    wts = (1.0 / k_map.astype(np.float64) ** 2)[solid]
    lab = labels[solid].astype(np.int64)
    size_lut = np.zeros(int(lab.max()) + 1 if lab.size else 1)
    for i, d in sizes_m.items():
        if i < size_lut.size:
            size_lut[i] = d
    px_size = size_lut[lab]  # 0 for the fines bed
    order = np.argsort(px_size)
    cum = np.cumsum(wts[order])
    total = cum[-1]
    idx = np.searchsorted(px_size[order], grid, side="left")
    passing = np.where(idx > 0, cum[np.maximum(idx - 1, 0)], 0.0) / total
    return grid, np.maximum.accumulate(passing)


def truth_on_sieves(pile: SynthPile) -> np.ndarray:
    return np.interp(np.log(SIEVES), np.log(pile.truth_sizes), pile.truth_passing)
