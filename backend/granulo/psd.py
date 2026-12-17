from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .distributions import MODELS, FitResult, curve_metrics, fit_curve, fit_fragments_mle, get_model
from .measure import AdmissibleGrid, AreaSummary, FragmentTable, ht_weights
from .segment import VOID
from .settings import BEST_FIT, Settings

SIEVES = 0.001 * 2.0 ** (
    np.arange(-20, 61) / 4.0
)  # 0.031 mm ... 32.8 m in 2^(1/4) steps (sqrt(2) sieves are every 2nd)

FINES_METHODS: dict[str, str] = {
    "local_delesse": "Local Delesse: unresolved solid counts as finer where each size is resolvable",
    "resolved": "Resolved fragments only (fines ignored)",
    "model": "Fitted model extrapolated below X_min",
    "manual": "Manual fines fraction below X_min",
}
WEIGHTINGS: dict[str, str] = {
    "area": "Projected area (Delesse principle)",
    "volume": "Ellipsoid volume of resolved fragments",
}


@dataclass
class PhotoPSD:
    sieves: np.ndarray
    region_m2: np.ndarray  # area of R(x)
    coarse_m2: np.ndarray  # local-Delesse estimate of fragment area >= x in R(x)
    solid_m2: np.ndarray  # solid (non-void) area of R(x)
    hist_area: np.ndarray  # per class [s_j, s_j+1): sum of w*A
    hist_volume: np.ndarray  # sum of w*V
    hist_count: np.ndarray  # sum of w
    hist_raw: np.ndarray  # interior fragments (unweighted)
    x_max: float  # largest fragment seen (m)
    size_metric: str
    n_min_px: float
    n_fragments: int
    n_interior: int
    areas: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, np.ndarray):
                d[k] = v.tolist()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> PhotoPSD:
        arr = {
            "sieves",
            "region_m2",
            "coarse_m2",
            "solid_m2",
            "hist_area",
            "hist_volume",
            "hist_count",
            "hist_raw",
        }
        return cls(**{k: (np.asarray(v, float) if k in arr else v) for k, v in d.items()})


@dataclass
class Curve:
    sizes: np.ndarray
    passing: np.ndarray  # fraction passing; NaN where not measured
    measured: np.ndarray  # bool
    x_min: float | None
    x_max: float
    method: str
    weighting: str
    warnings: list[str] = field(default_factory=list)

    def points(self) -> tuple[np.ndarray, np.ndarray]:
        return self.sizes[self.measured], self.passing[self.measured]

    def to_dict(self) -> dict:
        return {
            "sizes": self.sizes.tolist(),
            "passing": [None if not np.isfinite(v) else float(v) for v in self.passing],
            "measured": self.measured.tolist(),
            "x_min": self.x_min,
            "x_max": self.x_max,
            "method": self.method,
            "weighting": self.weighting,
            "warnings": list(self.warnings),
        }


def coarse_areas(
    labels: np.ndarray,
    roi: np.ndarray,
    k_map: np.ndarray,
    frags: FragmentTable,
    size: np.ndarray,
    k_min: np.ndarray,
    sieves: np.ndarray,
    k_edges: np.ndarray,
) -> np.ndarray:
    """Point-counting (Delesse) area of fragment material >= x inside R(x) = {k >= k_min(x)}.

    Every fragment pixel is classified by its fragment's size. A fragment cut by the area boundary is
    classified by its visible size, a lower bound, so its pixels can only err towards "fine" (thin
    slivers). Unlike edge-corrected weighting of whole fragments only, this keeps the boulders that
    a single photo cuts, which dominate the coarse end.
    """
    n_s = sieves.size
    if not len(frags):
        return np.zeros(n_s)
    sel = roi & (labels > 0) & (labels != VOID)
    lab = labels[sel].astype(np.int64)
    lut = np.zeros(int(frags.ids.max()) + 1)
    lut[frags.ids] = size
    px_size = lut[np.minimum(lab, lut.size - 1)]
    kk = k_map[sel].astype(np.float64)
    wts = 1.0 / kk**2
    cls = np.clip(np.searchsorted(sieves, px_size, side="right") - 1, -1, n_s - 1)  # size >= sieves[cls]
    keep = cls >= 0
    nb = k_edges.size - 1
    kb = np.clip(np.searchsorted(k_edges, kk[keep], side="right") - 1, 0, nb - 1)
    h = np.zeros((nb, n_s))
    np.add.at(h, (kb, cls[keep]), wts[keep])
    # C[j, s] = sum over pixels with k >= k_edges[j] and size >= sieves[s]
    c = np.zeros((nb + 1, n_s))
    c[:nb] = h[::-1].cumsum(0)[::-1][:, ::-1].cumsum(1)[:, ::-1]
    fj = np.interp(k_min, k_edges, np.arange(k_edges.size, dtype=float))
    j0 = np.clip(np.floor(fj).astype(int), 0, nb - 1)
    t = fj - j0
    s_idx = np.arange(n_s)
    out = c[j0, s_idx] * (1 - t) + c[j0 + 1, s_idx] * t
    return np.where(k_min > k_edges[-1], 0.0, out)


def photo_psd(
    frags: FragmentTable,
    grid: AdmissibleGrid,
    labels: np.ndarray,
    roi: np.ndarray,
    k_map: np.ndarray,
    *,
    n_min_px: float,
    areas: AreaSummary,
    size_metric: str = "minor",
    w_max: float = 4.0,
    sieves: np.ndarray = SIEVES,
) -> PhotoPSD:
    size = frags.size(size_metric) if len(frags) else np.zeros(0)
    interior = ~frags.touches_edge if len(frags) else np.zeros(0, bool)
    k_min = n_min_px / sieves
    region = grid.region_area(k_min)
    solid = grid.solid_area(k_min)
    size_c = frags.size(size_metric, completed=True) if len(frags) else np.zeros(0)
    coarse = coarse_areas(labels, roi.astype(bool), k_map, frags, size_c, k_min, sieves, grid.k_edges)

    w = ht_weights(frags, grid, n_min_px=n_min_px, w_max=w_max)
    n_cls = sieves.size - 1
    hist_area = np.zeros(n_cls)
    hist_vol = np.zeros(n_cls)
    hist_n = np.zeros(n_cls)
    hist_raw = np.zeros(n_cls)
    if len(frags):
        cls = np.searchsorted(sieves, size, side="right") - 1
        ok = interior & (cls >= 0) & (cls < n_cls)
        np.add.at(hist_area, cls[ok], (w * frags.area_m2)[ok])
        np.add.at(hist_vol, cls[ok], (w * frags.volume_m3())[ok])
        np.add.at(hist_n, cls[ok], w[ok])
        np.add.at(hist_raw, cls[ok], 1.0)
    return PhotoPSD(
        sieves=np.asarray(sieves, float),
        region_m2=region,
        coarse_m2=coarse,
        solid_m2=solid,
        hist_area=hist_area,
        hist_volume=hist_vol,
        hist_count=hist_n,
        hist_raw=hist_raw,
        x_max=float(size_c.max()) if size_c.size else 0.0,
        size_metric=size_metric,
        n_min_px=float(n_min_px),
        n_fragments=int(len(frags)),
        n_interior=int(interior.sum()) if len(frags) else 0,
        areas=asdict(areas),
    )


def isotonic(y: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """Weighted non-decreasing least-squares fit (pool-adjacent-violators)."""
    y = np.asarray(y, float)
    w = np.ones_like(y) if w is None else np.maximum(np.asarray(w, float), 1e-12)
    vals, wts, cnt = [], [], []
    for yi, wi in zip(y, w, strict=True):
        vals.append(yi)
        wts.append(wi)
        cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2, c2 = vals.pop(), wts.pop(), cnt.pop()
            v1, w1, c1 = vals.pop(), wts.pop(), cnt.pop()
            vals.append((v1 * w1 + v2 * w2) / (w1 + w2))
            wts.append(w1 + w2)
            cnt.append(c1 + c2)
    return np.repeat(vals, cnt)


def x_min_of(psd: PhotoPSD, min_cells: float = 100.0) -> float | None:
    cells = psd.region_m2 / (np.pi / 4.0 * psd.sieves**2)
    ok = np.nonzero((cells >= min_cells) & (psd.solid_m2 > 0))[0]
    return float(psd.sieves[ok[0]]) if ok.size else None


def curve_from(
    psd: PhotoPSD,
    *,
    fines: str = "local_delesse",
    weighting: str = "area",
    manual_fines: float | None = None,
    min_cells: float = 100.0,
) -> Curve:
    if fines not in FINES_METHODS:
        raise ValueError(f"Unknown fines method '{fines}'")
    if weighting not in WEIGHTINGS:
        raise ValueError(f"Unknown weighting '{weighting}'")
    warnings: list[str] = []
    x = psd.sieves
    p = np.full_like(x, np.nan)
    if fines == "local_delesse" and weighting == "volume":
        warnings.append("Local Delesse is an area estimator; with volume weighting fines are ignored.")
        fines = "resolved"
    x_min = x_min_of(psd, min_cells)
    if x_min is None or psd.x_max <= 0:
        return Curve(
            x,
            p,
            np.zeros_like(x, bool),
            x_min,
            psd.x_max,
            fines,
            weighting,
            warnings + ["Too few resolvable fragments to build a curve."],
        )
    j_top = int(np.searchsorted(x, psd.x_max, side="right"))  # first sieve above every fragment
    j_top = min(j_top, x.size - 1)
    j_min = int(np.searchsorted(x, x_min, side="left"))
    measured = np.zeros_like(x, bool)
    measured[j_min : j_top + 1] = True

    if fines == "local_delesse":
        with np.errstate(invalid="ignore", divide="ignore"):
            raw = 1.0 - psd.coarse_m2 / psd.solid_m2
        measured &= psd.solid_m2 > 0
        idx = np.nonzero(measured)[0]
        if idx.size:
            vals = np.clip(raw[idx], 0.0, 1.0)
            p[idx] = np.clip(isotonic(vals, psd.solid_m2[idx]), 0.0, 1.0)
    else:
        q = psd.hist_area if weighting == "area" else psd.hist_volume
        q_cond = q[j_min:]
        total = float(q_cond.sum())
        if total <= 0:
            return Curve(
                x,
                p,
                np.zeros_like(x, bool),
                x_min,
                psd.x_max,
                fines,
                weighting,
                warnings + ["No resolved fragments above X_min."],
            )
        cum = np.concatenate([[0.0], np.cumsum(q_cond)]) / total  # at sieves j_min, j_min+1, ...
        n_avail = min(cum.size, x.size - j_min)
        p[j_min : j_min + n_avail] = cum[:n_avail]
        if fines == "manual":
            f = float(manual_fines or 0.0)
            if not 0.0 <= f < 1.0:
                raise ValueError("Manual fines fraction must be in [0, 1).")
            p = f + (1.0 - f) * p
        elif fines == "model":
            warnings.append("Fines below X_min come from the fitted model (see the model table).")
    p[~measured] = np.nan
    return Curve(x, p, measured, x_min, psd.x_max, fines, weighting, warnings)


def apply_model_fines(curve: Curve, f_at_xmin: float) -> Curve:
    """Rescale a resolved-only curve so the fraction below X_min is ``f_at_xmin``."""
    p = f_at_xmin + (1.0 - f_at_xmin) * curve.passing
    return Curve(
        curve.sizes,
        p,
        curve.measured.copy(),
        curve.x_min,
        curve.x_max,
        curve.method,
        curve.weighting,
        list(curve.warnings),
    )


def size_at(curve: Curve, q: float) -> float | None:
    """Size at which a fraction ``q`` passes (log-interpolated), if inside the measured range."""
    x, p = curve.points()
    if x.size < 2 or q < p[0] or q > p[-1]:
        return None
    j = int(np.argmax(p >= q))
    if j == 0:
        return float(x[0])
    p0, p1 = p[j - 1], p[j]
    if p1 <= p0:
        return float(x[j])
    t = (q - p0) / (p1 - p0)
    return float(np.exp(np.log(x[j - 1]) + t * (np.log(x[j]) - np.log(x[j - 1]))))


def passing_at(curve: Curve, size: float) -> float | None:
    x, p = curve.points()
    if x.size < 2 or size < x[0] or size > x[-1]:
        return None
    return float(np.interp(np.log(size), np.log(x), p))


MERGE_MODES = {
    "pooled": "Pooled over photos (sieve-by-sieve area ratios)",
    "equal": "Mean of photo curves (equal weight per photo)",
    "weighted": "Weighted mean of photo curves (e.g. tonnage)",
}


def pool_psds(psds: list[PhotoPSD]) -> PhotoPSD:
    if not psds:
        raise ValueError("No photos to pool.")
    first = psds[0]
    for q in psds[1:]:
        if q.size_metric != first.size_metric or not np.allclose(q.sieves, first.sieves):
            raise ValueError("Photos were measured with different size metrics or sieve grids.")
    s = lambda name: np.sum([getattr(q, name) for q in psds], axis=0)  # noqa: E731
    areas: dict[str, float] = {}
    for q in psds:
        for k, v in q.areas.items():
            areas[k] = areas.get(k, 0.0) + float(v)
    return PhotoPSD(
        sieves=first.sieves.copy(),
        region_m2=s("region_m2"),
        coarse_m2=s("coarse_m2"),
        solid_m2=s("solid_m2"),
        hist_area=s("hist_area"),
        hist_volume=s("hist_volume"),
        hist_count=s("hist_count"),
        hist_raw=s("hist_raw"),
        x_max=max(q.x_max for q in psds),
        size_metric=first.size_metric,
        n_min_px=first.n_min_px,
        n_fragments=sum(q.n_fragments for q in psds),
        n_interior=sum(q.n_interior for q in psds),
        areas=areas,
    )


def merge_curves(
    psds: list[PhotoPSD],
    *,
    mode: str = "pooled",
    weights: list[float] | None = None,
    **curve_kw,
) -> Curve:
    if mode not in MERGE_MODES:
        raise ValueError(f"Unknown merge mode '{mode}'")
    if mode == "pooled":
        return curve_from(pool_psds(psds), **curve_kw)
    curves = [curve_from(q, **curve_kw) for q in psds]
    w = np.ones(len(curves)) if (mode == "equal" or weights is None) else np.asarray(weights, float)
    if w.shape[0] != len(curves) or np.any(w < 0):
        raise ValueError("One non-negative weight per photo is required.")
    stack = np.array([c.passing for c in curves])
    have = np.isfinite(stack) & (w[:, None] > 0)
    num = np.where(have, stack * w[:, None], 0.0).sum(0)
    den = np.where(have, w[:, None], 0.0).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(den > 0, num / den, np.nan)
    measured = den > 0
    p = np.maximum.accumulate(np.where(measured, p, -np.inf))  # keep the mean curve monotone
    p = np.where(measured, p, np.nan)
    x_mins = [c.x_min for c in curves if c.x_min is not None]
    warnings = sorted({wmsg for c in curves for wmsg in c.warnings})
    return Curve(
        curves[0].sizes,
        p,
        measured,
        min(x_mins) if x_mins else None,
        max(c.x_max for c in curves),
        curves[0].method,
        curves[0].weighting,
        warnings,
    )


@dataclass
class Band:
    level: float
    lower: np.ndarray
    upper: np.ndarray
    size_ci: dict[str, tuple[float | None, float | None]] = field(default_factory=dict)
    n_boot: int = 0

    def to_dict(self) -> dict:
        f = lambda a: [None if not np.isfinite(v) else float(v) for v in a]  # noqa: E731
        return {
            "level": self.level,
            "lower": f(self.lower),
            "upper": f(self.upper),
            "size_ci": {k: list(v) for k, v in self.size_ci.items()},
            "n_boot": self.n_boot,
        }


def bootstrap_band(
    psds: list[PhotoPSD],
    *,
    n_boot: int = 400,
    level: float = 0.90,
    seed: int = 0,
    mode: str = "pooled",
    weights: list[float] | None = None,
    quantiles: tuple[float, ...] = (0.5, 0.8),
    **curve_kw,
) -> Band | None:
    """Percentile bootstrap over photos (resampled with replacement). None with < 2 photos."""
    n = len(psds)
    if n < 2:
        return None
    rng = np.random.default_rng(seed)
    curves = []
    sizes: dict[str, list[float]] = {f"P{int(q * 100)}": [] for q in quantiles}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        sample = [psds[i] for i in idx]
        wts = [weights[i] for i in idx] if weights is not None else None
        c = merge_curves(sample, mode=mode, weights=wts, **curve_kw)
        curves.append(c.passing)
        for q in quantiles:
            v = size_at(c, q)
            if v is not None:
                sizes[f"P{int(q * 100)}"].append(v)
    arr = np.array(curves)
    a = (1 - level) / 2
    with np.errstate(invalid="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lower = np.nanquantile(arr, a, axis=0)
            upper = np.nanquantile(arr, 1 - a, axis=0)
    size_ci = {
        k: (
            (float(np.quantile(v, a)), float(np.quantile(v, 1 - a)))
            if len(v) >= max(20, n_boot // 4)
            else (None, None)
        )
        for k, v in sizes.items()
    }
    return Band(level, lower, upper, size_ci, n_boot)


def outlier_photos(psds: list[PhotoPSD], *, z_limit: float = 2.0, **curve_kw) -> list[dict]:
    """Photos whose P50 differs strongly from the others (log-scale z-score). Needs >= 4 photos."""
    p50 = [size_at(curve_from(q, **curve_kw), 0.5) for q in psds]
    vals = np.array([np.log(v) if v else np.nan for v in p50])
    ok = np.isfinite(vals)
    out = []
    if ok.sum() < 4:
        return out
    mu, sd = float(np.mean(vals[ok])), float(np.std(vals[ok], ddof=1))
    if sd <= 0:
        return out
    for i, v in enumerate(vals):
        if np.isfinite(v):
            z = (v - mu) / sd
            if abs(z) > z_limit:
                out.append({"index": i, "p50": p50[i], "z": float(z)})
    return out


QUANTILES = (0.5, 0.8)
MEAN_STEPS = 200  # quantiles averaged for the mean size
MEAN_MODEL_SHARE = 0.10  # above this share of the mean, it counts as coming from the model


@dataclass
class Value:
    value: float | None
    source: str  # "measured" | "model" | "none"

    def to_dict(self) -> dict:
        return {"value": self.value, "source": self.source}


@dataclass
class Results:
    curve: Curve
    fits: dict[str, FitResult]
    primary: str
    best: str  # the model that fits the measured curve best ("" when none fitted)
    sizes: dict[str, Value]  # P50, P80
    mean: Value  # mean size by mass
    fines: Value  # fraction finer than the fines size
    band: dict | None = None
    outliers: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    n_photos: int = 1
    areas: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "curve": self.curve.to_dict(),
            "fits": {k: v.to_dict() for k, v in self.fits.items()},
            "primary": self.primary,
            "best": self.best,
            "sizes": {k: v.to_dict() for k, v in self.sizes.items()},
            "mean": self.mean.to_dict(),
            "fines": self.fines.to_dict(),
            "band": self.band,
            "outliers": self.outliers,
            "warnings": self.warnings,
            "n_photos": self.n_photos,
            "areas": self.areas,
        }


def fit_models(
    curve: Curve,
    settings: Settings,
    fragments: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, FitResult]:
    """Fit every enabled model. ``fragments`` = (sizes, weights) enables the MLE option."""
    x, p = curve.points()
    out: dict[str, FitResult] = {}
    truncated = curve.method == "model"
    for key in settings.fit.models:
        if key not in MODELS:
            continue
        model = get_model(key)
        fixed = settings.fit.fixed.get(key)
        if (
            settings.fit.method == "mle"
            and fragments is not None
            and curve.x_min is not None
            and not truncated
        ):
            r = fit_fragments_mle(
                model, fragments[0], fragments[1], x_min=curve.x_min, fixed=fixed, curve=(x, p)
            )
        else:
            r = fit_curve(
                model, x, p, x_min=curve.x_min, fixed=fixed, truncate_at=curve.x_min if truncated else None
            )
        out[key] = r
    return out


def judge_points(curve: Curve) -> tuple[np.ndarray, np.ndarray]:
    """The measured points every model is judged on: from X_min up to the first point at 99 % passing or more."""
    x, p = curve.points()
    ok = np.isfinite(x) & np.isfinite(p) & (x > 0)
    if curve.x_min is not None:
        ok &= x >= curve.x_min * (1 - 1e-9)
    x, p = x[ok], np.clip(p[ok], 0.0, 1.0)
    order = np.argsort(x)
    x, p = x[order], p[order]
    reached = np.nonzero(p >= 0.99)[0]
    keep = (np.arange(x.size) <= reached[0]) if reached.size else np.ones(x.size, bool)
    keep &= p > 1e-4
    return x[keep], p[keep]


def judge_fits(fits: dict[str, FitResult], curve: Curve, order: list[str]) -> str:
    """Score every fitted model on the same measured points, rank them, and return the best one's key.

    Each model is fitted over its own range (Gates-Gaudin-Schuhmann only below about P80), but all are judged on
    the whole measured curve, so their errors compare: ``rmse``, ``r2`` and ``ks`` are replaced by these scores.
    The best fit has the lowest RMSE. Only an exact tie (equal to 0.01 percentage points, as for Kuz-Ram and
    Rosin-Rammler, which are the same curve) goes to the model with fewer parameters, then to the order of the
    settings.
    """
    x, p = judge_points(curve)
    x0 = curve.x_min if curve.method == "model" else None  # fits of the resolved part only (conditional)
    scored = []
    for key, f in fits.items():
        f.rank = None
        if not f.success or key not in MODELS or not x.size:
            continue
        rmse, r2, ks = curve_metrics(get_model(key), f.theta(), x, p, x0)
        f.rmse, f.r2, f.ks = rmse, r2, ks
        if np.isfinite(rmse):
            scored.append(
                (round(rmse, 4), len(f.params), order.index(key) if key in order else len(order), key)
            )
    if not scored:
        return ""
    scored.sort()  # by RMSE, then fewer parameters, then the order of the settings
    for i, item in enumerate(scored):
        fits[item[-1]].rank = i + 1
    return scored[0][-1]


def choose_primary(fits: dict[str, FitResult], wanted: str, best: str) -> str:
    """The model asked for in the settings, or the best-fitting one ('best', or when the one asked for is off)."""
    if wanted != BEST_FIT and wanted in fits:
        return wanted
    return best or next(iter(fits), "")


def _model_value(fit: FitResult | None, fn) -> Value:
    if fit is None or not fit.success:
        return Value(None, "none")
    try:
        v = float(fn(get_model(fit.model), fit.theta()))
    except (ValueError, FloatingPointError):
        return Value(None, "none")
    return Value(v if np.isfinite(v) else None, "model" if np.isfinite(v) else "none")


def mean_size(curve: Curve, fit: FitResult | None) -> Value:
    """Mean size by mass: the average of x(q) over every share passing q from 0 to 1.

    Each size is read off the measured curve where it reaches that share, and off the fitted model elsewhere.
    """
    q = (np.arange(MEAN_STEPS) + 0.5) / MEAN_STEPS
    read = [size_at(curve, float(v)) for v in q]
    x = np.array([np.nan if v is None else v for v in read], float)
    gaps = np.isnan(x)
    if gaps.any():
        if fit is None or not fit.success:
            return Value(None, "none")
        try:
            x[gaps] = get_model(fit.model).ppf(q[gaps], fit.theta())
        except (ValueError, FloatingPointError):
            return Value(None, "none")
    total = float(x.sum())
    if not np.isfinite(total) or total <= 0:
        return Value(None, "none")
    modelled = float(x[gaps].sum()) / total
    return Value(total / MEAN_STEPS, "model" if modelled > MEAN_MODEL_SHARE else "measured")


def compute_results(
    psds: list[PhotoPSD],
    settings: Settings,
    *,
    fragments: tuple[np.ndarray, np.ndarray] | None = None,
    weights: list[float] | None = None,
    with_band: bool = True,
) -> Results:
    ps = settings.psd
    curve_kw = {
        "fines": ps.fines,
        "weighting": ps.weighting,
        "manual_fines": ps.manual_fines,
        "min_cells": ps.min_cells,
    }
    curve = merge_curves(psds, mode=settings.merge.mode, weights=weights, **curve_kw)
    fits = fit_models(curve, settings, fragments)
    order = list(settings.fit.models)
    best = judge_fits(fits, curve, order)
    primary = choose_primary(fits, settings.fit.primary_model, best)
    pfit = fits.get(primary)
    warnings = list(curve.warnings)

    if curve.method == "model":
        if pfit is not None and pfit.success and curve.x_min is not None:
            f0 = float(get_model(primary).cdf(np.array([curve.x_min]), pfit.theta())[0])
            curve = apply_model_fines(curve, f0)
            # re-fit the other models to the completed curve so all describe the same data
            completed = Curve(
                curve.sizes,
                curve.passing,
                curve.measured,
                curve.x_min,
                curve.x_max,
                "model_completed",
                curve.weighting,
                curve.warnings,
            )
            refit = fit_models(completed, settings, None)
            refit[primary] = pfit
            fits = refit
            best = judge_fits(fits, completed, order)  # judged on the completed curve, like the re-fits
        else:
            warnings.append("The primary model could not be fitted, so fines below X_min are not estimated.")

    sizes: dict[str, Value] = {}
    for q in QUANTILES:
        v = size_at(curve, q)
        name = f"P{int(round(q * 100))}"
        sizes[name] = (
            Value(v, "measured")
            if v is not None
            else _model_value(pfit, lambda m, th, q=q: m.ppf(np.array([q]), th)[0])
        )

    def frac_at(size: float) -> Value:
        v = passing_at(curve, size)
        if v is not None:
            return Value(v, "measured")
        x, _ = curve.points()
        if x.size and size > x[-1]:
            return Value(1.0, "measured")
        return _model_value(pfit, lambda m, th: m.cdf(np.array([size]), th)[0])

    fines = frac_at(settings.report.fines_m)

    band = None
    if with_band and len(psds) >= 2 and settings.merge.n_boot > 0:
        b = bootstrap_band(
            psds,
            n_boot=settings.merge.n_boot,
            level=settings.merge.level,
            mode=settings.merge.mode,
            weights=weights,
            **curve_kw,
        )
        band = b.to_dict() if b is not None else None
    if len(psds) < 5 and len(psds) > 1:
        warnings.append(f"Only {len(psds)} photos: the results are uncertain (5 or more recommended).")
    outliers = outlier_photos(psds, **curve_kw) if len(psds) >= 4 else []

    areas: dict[str, float] = {}
    for q in psds:
        for k, v in q.areas.items():
            areas[k] = areas.get(k, 0.0) + float(v)
    return Results(
        curve=curve,
        fits=fits,
        primary=primary,
        best=best,
        sizes=sizes,
        mean=mean_size(curve, pfit),
        fines=fines,
        band=band,
        outliers=outliers,
        warnings=warnings,
        n_photos=len(psds),
        areas=areas,
    )
