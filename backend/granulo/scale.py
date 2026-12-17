"""Scale references (balls, known lengths, ArUco markers, scene widths) and the scale field k(x, y)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Literal

import cv2
import numpy as np

FieldModel = Literal["constant", "rows", "affine"]

MIN_BALL_PX = 40  # a scale ball narrower than this (minor axis, original px) gives a rough scale


@dataclass
class ScaleRef:
    """A scale reference measured in the image: local scale ``k`` (px/m) at (x, y)."""

    kind: str  # sphere | line | aruco | gsd | manual
    x: float
    y: float
    k: float
    sigma_rel: float = 0.0  # relative 1-sigma uncertainty of k
    weight: float = 1.0
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> ScaleRef:
        keys = ("kind", "x", "y", "k", "sigma_rel", "weight", "meta")
        return cls(**{k: d[k] for k in keys if k in d})


@dataclass
class ScaleField:
    model: FieldModel
    a: float
    bx: float
    by: float
    refs: list[ScaleRef] = field(default_factory=list)
    residuals_rel: list[float] = field(default_factory=list)
    loo_rel: float | None = None  # leave-one-out relative RMS error (needs spare references)
    warnings: list[str] = field(default_factory=list)

    # --- evaluation ------------------------------------------------------------
    def k(self, x, y) -> np.ndarray:
        return self.a + self.bx * np.asarray(x, float) + self.by * np.asarray(y, float)

    def k_map(self, height: int, width: int) -> np.ndarray:
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        return (self.a + self.bx * xx + self.by * yy).astype(np.float32)

    def scaled(self, s: float) -> ScaleField:
        """Field for an image resampled by ``s`` (x_w = s*x_o): k_w(x_w, y_w) = s*k_o(x_w/s, y_w/s)."""
        return ScaleField(
            model=self.model,
            a=self.a * s,
            bx=self.bx,
            by=self.by,
            refs=self.refs,
            residuals_rel=self.residuals_rel,
            loo_rel=self.loo_rel,
            warnings=list(self.warnings),
        )

    def vanishing_line(self) -> tuple[float, float, float] | None:
        """Line where k = 0 as (bx, by, a) with bx*x + by*y + a = 0; None for a constant field."""
        if self.bx == 0 and self.by == 0:
            return None
        return (self.bx, self.by, self.a)

    def range_over(self, height: int, width: int, mask: np.ndarray | None = None) -> tuple[float, float]:
        if mask is None:
            corners = self.k(np.array([0, width, 0, width]), np.array([0, 0, height, height]))
            return float(corners.min()), float(corners.max())
        ys, xs = np.nonzero(mask)
        if ys.size == 0:
            return float("nan"), float("nan")
        vals = self.k(xs, ys)
        return float(vals.min()), float(vals.max())

    def to_dict(self) -> dict:
        d = asdict(self)
        d["refs"] = [r.to_dict() for r in self.refs]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> ScaleField:
        return cls(
            model=d["model"],
            a=float(d["a"]),
            bx=float(d["bx"]),
            by=float(d["by"]),
            refs=[ScaleRef.from_dict(r) for r in d.get("refs", [])],
            residuals_rel=list(d.get("residuals_rel", [])),
            loo_rel=d.get("loo_rel"),
            warnings=list(d.get("warnings", [])),
        )


def _design_matrix(refs: list[ScaleRef], model: FieldModel) -> np.ndarray:
    xs = np.array([r.x for r in refs], float)
    ys = np.array([r.y for r in refs], float)
    ones = np.ones_like(xs)
    if model == "constant":
        return ones[:, None]
    if model == "rows":
        return np.column_stack([ones, ys])
    return np.column_stack([ones, xs, ys])


def _solve(refs: list[ScaleRef], model: FieldModel) -> tuple[float, float, float]:
    ks = np.array([r.k for r in refs], float)
    w = np.array([r.weight for r in refs], float)
    sw = np.sqrt(np.maximum(w, 1e-12))
    a_mat = _design_matrix(refs, model) * sw[:, None]
    coef, *_ = np.linalg.lstsq(a_mat, ks * sw, rcond=None)
    if model == "constant":
        return float(coef[0]), 0.0, 0.0
    if model == "rows":
        return float(coef[0]), 0.0, float(coef[1])
    return float(coef[0]), float(coef[1]), float(coef[2])


def fit_scale_field(
    refs: list[ScaleRef],
    model: FieldModel | Literal["auto"] = "auto",
    image_shape: tuple[int, int] | None = None,
) -> ScaleField:
    """Fit k(x, y) to references. ``image_shape`` = (height, width) in original pixels, for checks."""
    refs = [r for r in refs if r.k > 0 and np.isfinite(r.k)]
    if not refs:
        raise ValueError("At least one scale reference with a positive scale is needed.")
    warnings: list[str] = []
    n = len(refs)
    # a ball's outline is found to about a pixel, so a small ball gives a rough scale (1 px in 30 ~ 3 %)
    small = sorted(
        r.meta["minor_px"] for r in refs if r.kind == "sphere" and 0 < r.meta.get("minor_px", 0) < MIN_BALL_PX
    )
    if small:
        warnings.append(
            f"A scale ball is only {small[0]:.0f} px across (at least {MIN_BALL_PX} px recommended): "
            "the scale may be off by several percent. Put the far ball closer, or take the photo closer."
        )
    if model == "auto":
        model = "constant" if n == 1 else ("rows" if n == 2 else "affine")

    if model == "rows":
        ys = [r.y for r in refs]
        span = max(ys) - min(ys)
        h = image_shape[0] if image_shape else max(ys) + 1
        if span < 0.1 * h:
            warnings.append(
                "Scale references are at almost the same height, so perspective cannot be measured; "
                "a constant scale is used. Place one reference near the top and one near the bottom."
            )
            model = "constant"
        else:
            warnings.append(
                edge_note(refs)
                or "Two references: scale is assumed to change only from top to bottom (camera held level)."
            )
    if model == "affine":
        pts = np.array([[r.x, r.y] for r in refs], float)
        centred = pts - pts.mean(axis=0)
        scale = max(float(np.abs(centred).max()), 1.0)
        if n < 3 or np.linalg.matrix_rank(centred / scale, tol=1e-3) < 2:
            warnings.append("References are collinear; falling back to a top-to-bottom scale model.")
            model = "rows"

    a, bx, by = _solve(refs, model)
    fld = ScaleField(model=model, a=a, bx=bx, by=by, refs=refs, warnings=warnings)
    fld.residuals_rel = [float((fld.k(r.x, r.y) - r.k) / r.k) for r in refs]

    n_params = {"constant": 1, "rows": 2, "affine": 3}[model]
    if n > n_params:
        errs = []
        for i in range(n):
            sub = refs[:i] + refs[i + 1 :]
            a_i, bx_i, by_i = _solve(sub, model)
            pred = a_i + bx_i * refs[i].x + by_i * refs[i].y
            errs.append((pred - refs[i].k) / refs[i].k)
        fld.loo_rel = float(np.sqrt(np.mean(np.square(errs))))

    if image_shape is not None:
        h, w = image_shape
        kmin, kmax = fld.range_over(h, w)
        if kmin <= 0:
            fld.warnings.append(
                "The fitted scale reaches zero inside the photo (horizon/vanishing line in view): "
                "the analysis area must stay well below it."
            )
        elif kmax / kmin > 4.0:
            fld.warnings.append(
                f"Scale changes {kmax / kmin:.1f}x across the photo (strong perspective); "
                "far fragments are measured with much lower resolution."
            )
    return fld


def reference_span_rows(
    fld: ScaleField, margin: float = 0.1, height: int | None = None
) -> tuple[float, float]:
    """Rows covered by the references, extended by ``margin`` of their span (for ROI clipping)."""
    ys = [r.y for r in fld.refs]
    lo, hi = min(ys), max(ys)
    span = max(hi - lo, 1.0)
    lo, hi = lo - margin * span, hi + margin * span
    if height is not None:
        lo, hi = max(0.0, lo), min(float(height), hi)
    return lo, hi


EDGES = ("top", "bottom")


def edge_refs(
    width: int, height: int, top_width_m: float, bottom_width_m: float, source: str
) -> list[ScaleRef]:
    """References on the top and bottom rows, from the scene widths there (m). ``source``: default | manual."""
    if top_width_m <= 0 or bottom_width_m <= 0:
        raise ValueError("Scene widths must be positive.")
    x = (width - 1) / 2.0
    return [
        ScaleRef(
            "manual",
            x,
            y,
            width / w_m,
            meta={"source": source, "edge": edge, "width_m": float(w_m)},
        )
        for edge, y, w_m in (("top", 0.0, top_width_m), ("bottom", float(height - 1), bottom_width_m))
    ]


def edge_widths(refs: list[ScaleRef]) -> tuple[float, float, str] | None:
    """(top width, bottom width, source) when ``refs`` are exactly a scale set from scene widths."""
    by_edge = {r.meta.get("edge"): r for r in refs if r.kind == "manual"}
    if len(refs) != 2 or set(by_edge) != set(EDGES):
        return None
    top, bottom = by_edge["top"], by_edge["bottom"]
    return float(top.meta["width_m"]), float(bottom.meta["width_m"]), str(top.meta.get("source", "manual"))


def edge_note(refs: list[ScaleRef]) -> str | None:
    """What a scale from scene widths assumes, in place of the two-reference warning."""
    w = edge_widths(refs)
    if w is None:
        return None
    top, bottom, source = w
    widths = f"{top:.3g} m wide along the top edge of the photo and {bottom:.3g} m along the bottom edge"
    if source == "default":
        return (
            f"Default scale: no scale object was found, so the scene is taken as {widths}. Sizes are only as "
            "right as these widths: check them in the Scale step, or photograph the scale balls."
        )
    return f"Scale set by hand: the scene is taken as {widths}."


# OpenCV HSV ranges (H in [0, 180)).
COLOR_PRESETS: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
    "magenta": [((138, 70, 60), (172, 255, 255))],
    "blue": [((95, 90, 45), (130, 255, 255))],
    "orange": [((5, 120, 100), (22, 255, 255))],
    "red": [((0, 120, 80), (6, 255, 255)), ((172, 120, 80), (180, 255, 255))],
    "yellow": [((22, 110, 110), (35, 255, 255))],
    "green": [((40, 80, 50), (85, 255, 255))],
}


@dataclass
class EllipseCandidate:
    cx: float
    cy: float
    major: float  # full axis length, px
    minor: float  # full axis length, px
    angle: float  # degrees, OpenCV convention
    score: float
    area_px: float
    refined: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def color_mask(rgb: np.ndarray, color: str = "magenta") -> np.ndarray:
    if color not in COLOR_PRESETS:
        raise ValueError(f"Unknown ball colour '{color}'. Choose from {', '.join(COLOR_PRESETS)}.")
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in COLOR_PRESETS[color]:
        mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    # fill holes (specular highlights inside the ball)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


CHROMA_DAMP = 30.0  # keeps the chromaticity of near-black pixels (noise) close to zero
MIN_CHROMA_STEP2 = 0.002  # squared chromaticity difference below which a ray is ignored


def chromaticity(rgb: np.ndarray) -> np.ndarray:
    """RGB divided by brightness: a shaded and a lit part of the ball match, as do a dark and a bright grey."""
    img = rgb.astype(np.float32)
    return img / (img.sum(axis=-1, keepdims=True) + CHROMA_DAMP)


def _refine(rgb: np.ndarray, cand: EllipseCandidate, n_rays: int = 120) -> EllipseCandidate:
    """Sub-pixel boundary from radial colour profiles.

    Along each ray the chromaticity is projected onto the segment from the ball's (inside) to the local
    surrounding's (outside); the 50 % crossing is the edge. This undoes the threshold/anti-aliasing bias of a
    binary mask. Chromaticity, not raw colour: in raw RGB a dark gap next to the ball is closer to (shaded)
    magenta than the bright rock is, and the edge would be found outside the ball.
    """
    img = chromaticity(rgb)
    h, w = img.shape[:2]
    r_mean = 0.25 * (cand.major + cand.minor)
    radii = np.linspace(0.4 * r_mean, 1.6 * r_mean, 121)
    inner = radii <= 0.75 * r_mean
    outer = radii >= 1.3 * r_mean
    pts = []
    for t in np.linspace(0, 2 * np.pi, n_rays, endpoint=False):
        xs = (cand.cx + radii * np.cos(t)).astype(np.float32)[None, :]
        ys = (cand.cy + radii * np.sin(t)).astype(np.float32)[None, :]
        if xs.min() < 0 or ys.min() < 0 or xs.max() > w - 2 or ys.max() > h - 2:
            continue
        prof = cv2.remap(img, xs, ys, cv2.INTER_LINEAR)[0]  # (n, 3)
        c_in = np.median(prof[inner], axis=0)
        c_out = np.median(prof[outer], axis=0)
        d = c_in - c_out
        dd = float(d @ d)
        if dd < MIN_CHROMA_STEP2:  # colours too similar along this ray
            continue
        frac = (prof - c_out) @ d / dd  # 1 inside, 0 outside
        below = np.nonzero(frac < 0.5)[0]
        below = below[below > 0]
        if below.size == 0:
            continue
        i = below[0]
        v0, v1 = frac[i - 1], frac[i]
        f = (v0 - 0.5) / max(v0 - v1, 1e-6)
        r = radii[i - 1] + f * (radii[i] - radii[i - 1])
        pts.append((cand.cx + r * np.cos(t), cand.cy + r * np.sin(t)))
    if len(pts) < 12:
        return cand
    (cx, cy), (d1, d2), ang = cv2.fitEllipse(np.array(pts, np.float32))
    return EllipseCandidate(
        cx=float(cx),
        cy=float(cy),
        major=float(max(d1, d2)),
        minor=float(min(d1, d2)),
        angle=float(ang),
        score=cand.score,
        area_px=cand.area_px,
        refined=True,
    )


def detect_spheres(
    rgb: np.ndarray,
    color: str = "magenta",
    max_count: int = 4,
    min_diameter_px: float = 8.0,
    refine: bool = True,
) -> list[EllipseCandidate]:
    """Find ball-like blobs of the given colour, best first."""
    mask = color_mask(rgb, color)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cands: list[EllipseCandidate] = []
    min_area = np.pi * (min_diameter_px / 2) ** 2
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area or len(c) < 5:
            continue
        (cx, cy), (d1, d2), ang = cv2.fitEllipse(c)
        major, minor = max(d1, d2), min(d1, d2)
        if minor <= 0:
            continue
        fill = area / (np.pi / 4 * major * minor)
        hull_area = cv2.contourArea(cv2.convexHull(c))
        solidity = area / hull_area if hull_area > 0 else 0
        ratio = major / minor
        if ratio > 1.8 or solidity < 0.8 or not (0.75 <= fill <= 1.2):
            continue
        score = solidity * min(fill, 1 / fill) / ratio * np.log1p(area)
        cands.append(
            EllipseCandidate(
                float(cx), float(cy), float(major), float(minor), float(ang), float(score), float(area)
            )
        )
    cands.sort(key=lambda e: e.score, reverse=True)
    cands = cands[:max_count]
    if refine:
        cands = [_refine(rgb, e) for e in cands]
    return cands


def sphere_at(
    rgb: np.ndarray, x: float, y: float, color: str = "magenta", reach_px: float = 0.0
) -> EllipseCandidate | None:
    """The ball of the given colour at a clicked point, or at most ``reach_px`` outside its edge; None if there is none."""
    best, best_gap = None, float(reach_px)
    for c in detect_spheres(rgb, color, max_count=1000, refine=False):
        gap = max(math.hypot(c.cx - x, c.cy - y) - c.major / 2, 0.0)
        if gap <= best_gap and (best is None or gap < best_gap):
            best, best_gap = c, gap
    return None if best is None else _refine(rgb, best)


def sphere_ref(
    cx: float,
    cy: float,
    minor_px: float,
    diameter_m: float,
    *,
    major_px: float | None = None,
    angle: float | None = None,
    source: str = "manual",
) -> ScaleRef:
    if diameter_m <= 0 or minor_px <= 0:
        raise ValueError("Ball diameter and its size in the image must be positive.")
    return ScaleRef(
        kind="sphere",
        x=float(cx),
        y=float(cy),
        k=float(minor_px / diameter_m),
        sigma_rel=float(max(0.5 / minor_px, 0.002)),
        meta={
            "minor_px": float(minor_px),
            "major_px": float(major_px if major_px is not None else minor_px),
            "angle": float(angle or 0.0),
            "diameter_m": float(diameter_m),
            "source": source,
        },
    )


def snap_sphere(
    rgb: np.ndarray, cx: float, cy: float, radius_px: float, iterations: int = 2
) -> EllipseCandidate:
    """Fit a circle drawn by the user to the ball's real outline.

    Returns the drawn circle unchanged (``refined=False``) when no clear edge is found or the fit
    moves implausibly far from what was drawn.
    """
    r = float(radius_px)
    if r <= 0:
        raise ValueError("The ball radius must be positive.")
    drawn = EllipseCandidate(float(cx), float(cy), 2 * r, 2 * r, 0.0, 0.0, float(np.pi * r * r))
    h, w = rgb.shape[:2]
    m = int(np.ceil(1.8 * r)) + 2
    x0, y0 = max(0, int(cx) - m), max(0, int(cy) - m)
    x1, y1 = min(w, int(cx) + m + 1), min(h, int(cy) + m + 1)
    crop = rgb[y0:y1, x0:x1]
    cur = EllipseCandidate(drawn.cx - x0, drawn.cy - y0, 2 * r, 2 * r, 0.0, 0.0, drawn.area_px)
    for _ in range(iterations):
        nxt = _refine(crop, cur)
        if not nxt.refined:
            break
        cur = nxt
    if not cur.refined:
        return drawn
    r_new = 0.25 * (cur.major + cur.minor)
    moved = float(np.hypot(cur.cx + x0 - cx, cur.cy + y0 - cy))
    if abs(r_new / r - 1) > 0.35 or moved > 0.5 * r or cur.major / max(cur.minor, 1e-6) > 1.8:
        return drawn
    return EllipseCandidate(
        cur.cx + x0, cur.cy + y0, cur.major, cur.minor, cur.angle, 1.0, float(np.pi * r_new**2), True
    )


def line_ref(x1: float, y1: float, x2: float, y2: float, length_m: float, source: str = "manual") -> ScaleRef:
    length_px = math.hypot(x2 - x1, y2 - y1)
    if length_m <= 0 or length_px <= 0:
        raise ValueError("The reference length and its length in the image must be positive.")
    return ScaleRef(
        kind="line",
        x=(x1 + x2) / 2,
        y=(y1 + y2) / 2,
        k=length_px / length_m,
        sigma_rel=max(1.0 / length_px, 0.002),
        meta={"p1": [x1, y1], "p2": [x2, y2], "length_m": length_m, "length_px": length_px, "source": source},
    )


def _jacobian(h: np.ndarray, u: float, v: float) -> np.ndarray:
    w = h[2, 0] * u + h[2, 1] * v + h[2, 2]
    x = (h[0, 0] * u + h[0, 1] * v + h[0, 2]) / w
    y = (h[1, 0] * u + h[1, 1] * v + h[1, 2]) / w
    return np.array(
        [
            [(h[0, 0] - x * h[2, 0]) / w, (h[0, 1] - x * h[2, 1]) / w],
            [(h[1, 0] - y * h[2, 0]) / w, (h[1, 1] - y * h[2, 1]) / w],
        ]
    )


def aruco_ref_from_corners(corners: np.ndarray, marker_size_m: float, marker_id: int = -1) -> ScaleRef:
    """``corners`` = 4x2 image points in ArUco order (TL, TR, BR, BL)."""
    s = float(marker_size_m)
    obj = np.array([[0, 0], [s, 0], [s, s], [0, s]], np.float32)
    h = cv2.getPerspectiveTransform(obj, np.asarray(corners, np.float32).reshape(4, 2))
    jac = _jacobian(h, s / 2, s / 2)
    sv = np.linalg.svd(jac, compute_uv=False)
    centre = cv2.perspectiveTransform(np.array([[[s / 2, s / 2]]], np.float32), h)[0, 0]
    side_px = float(sv[0] * s)
    return ScaleRef(
        kind="aruco",
        x=float(centre[0]),
        y=float(centre[1]),
        k=float(sv[0]),
        sigma_rel=max(0.5 / side_px, 0.002),
        meta={
            "id": int(marker_id),
            "corners": np.asarray(corners, float).reshape(4, 2).tolist(),
            "marker_size_m": s,
            "foreshortening": float(sv[1] / sv[0]),
            "source": "auto",
        },
    )


def detect_aruco(rgb: np.ndarray, marker_size_m: float, dictionary: str = "DICT_5X5_100") -> list[ScaleRef]:
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("This OpenCV build has no ArUco module.")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    det = cv2.aruco.ArucoDetector(dic, cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None:
        return []
    return [
        aruco_ref_from_corners(c, marker_size_m, int(i)) for c, i in zip(corners, ids.ravel(), strict=True)
    ]
