"""Size-distribution models and their fitting."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.optimize import least_squares, minimize

LN2 = float(np.log(2.0))


@dataclass(frozen=True)
class ParamSpec:
    """One model parameter.

    ``is_size`` parameters are lengths in metres; ``log`` parameters are fitted in log space.
    ``unit`` is "m" for lengths, "fraction" for a share between 0 and 1, and "" for pure numbers.
    """

    name: str
    label: str
    unit: str
    is_size: bool
    log: bool
    description: str = ""


@dataclass(frozen=True)
class DataSummary:
    """Characteristic sizes of a measured curve, used for bounds and initial guesses."""

    x_lo: float  # smallest size with data
    x_top: float  # largest size with data (~ top size)
    x20: float
    x50: float
    x80: float
    p_lo: float  # passing fraction at x_lo


def summarize(x: np.ndarray, p: np.ndarray) -> DataSummary:
    """Interpolate x20/x50/x80 from a monotone measured curve (log-size interpolation)."""
    x = np.asarray(x, float)
    p = np.clip(np.asarray(p, float), 0.0, 1.0)
    order = np.argsort(x)
    x, p = x[order], p[order]
    p_mono = np.maximum.accumulate(p)
    lx = np.log(x)

    def at(q: float) -> float:
        if p_mono[-1] <= q:
            return float(x[-1])
        if p_mono[0] >= q:
            return float(x[0])
        # strictly increasing copy for interpolation
        jitter = np.arange(len(p_mono)) * 1e-12
        return float(np.exp(np.interp(q, p_mono + jitter, lx)))

    return DataSummary(
        x_lo=float(x[0]),
        x_top=float(x[-1]),
        x20=at(0.2),
        x50=at(0.5),
        x80=at(0.8),
        p_lo=float(p_mono[0]),
    )


class DistributionModel:
    """Base class. Subclasses set the class attributes and implement ``cdf``."""

    key: str = ""
    name: str = ""
    formula: str = ""
    params: tuple[ParamSpec, ...] = ()
    references: tuple[str, ...] = ()
    # Fit only below this measured quantile (e.g. Gates-Gaudin-Schuhmann fits the fines/mid range).
    fit_upper_quantile: float = 0.99
    # Parameters that are held fixed unless the user frees them (e.g. TCM fines component).
    default_fixed: dict[str, float] = {}

    @property
    def param_names(self) -> list[str]:
        return [p.name for p in self.params]

    # --- curve -----------------------------------------------------------------
    def cdf(self, x: np.ndarray, theta: dict[str, float]) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def ppf(self, q: np.ndarray | float, theta: dict[str, float]) -> np.ndarray:
        """Inverse CDF by vectorised bisection in log-size (override when closed-form)."""
        q = np.atleast_1d(np.asarray(q, float))
        lo = np.full(q.shape, np.log(1e-7))
        hi = np.full(q.shape, np.log(1e4))
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            below = self.cdf(np.exp(mid), theta) < q
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        return np.exp(0.5 * (lo + hi))

    def pdf(self, x: np.ndarray, theta: dict[str, float]) -> np.ndarray:
        """Density dP/dx by central differences in log-size (models may override)."""
        x = np.asarray(x, float)
        h = 1e-4
        up = self.cdf(x * np.exp(h), theta)
        dn = self.cdf(x * np.exp(-h), theta)
        return np.maximum((up - dn) / (2 * h * x), 0.0)

    # --- fitting support ---------------------------------------------------------
    def bounds(self, s: DataSummary) -> dict[str, tuple[float, float]]:  # pragma: no cover
        raise NotImplementedError

    def initial_guesses(self, s: DataSummary) -> list[dict[str, float]]:  # pragma: no cover
        raise NotImplementedError

    def derived(self, theta: dict[str, float]) -> dict[str, float]:
        """Extra quantities reported with a fit (x50, uniformity, ...)."""
        x50 = float(self.ppf(0.5, theta)[0])
        return {"x50": x50}

    def describe(self) -> dict:
        return {
            "key": self.key,
            "name": self.name,
            "formula": self.formula,
            "params": [
                {
                    "name": p.name,
                    "label": p.label,
                    "unit": p.unit,
                    "is_size": p.is_size,
                    "description": p.description,
                }
                for p in self.params
            ],
            "default_fixed": dict(self.default_fixed),
            "fit_upper_quantile": self.fit_upper_quantile,
            "references": list(self.references),
        }


def rr_uniformity_from_quantiles(x20: float, x80: float) -> float:
    """Rosin-Rammler n from two quantiles: ln(-ln(1-P)) is linear in ln x with slope n."""
    num = np.log(-np.log(1 - 0.8)) - np.log(-np.log(1 - 0.2))
    den = np.log(max(x80, 1e-12) / max(x20, 1e-12))
    if den <= 1e-9:
        return 1.0
    return float(np.clip(num / den, 0.2, 8.0))


class RosinRammler(DistributionModel):
    key = "rosin_rammler"
    name = "Rosin-Rammler"
    formula = "P(x) = 1 - exp[-(x/xc)^n]"
    params = (
        ParamSpec("xc", "Characteristic size xc", "m", True, True, "Size with 63.2 % passing"),
        ParamSpec("n", "Uniformity index n", "", False, True, "Higher n = more uniform fragmentation"),
    )
    references = (
        "Rosin, P., Rammler, E. (1933). The laws governing the fineness of powdered coal. J. Inst. Fuel 7, 29-36.",
    )

    def cdf(self, x, theta):
        x = np.maximum(np.asarray(x, float), 0.0)
        return 1.0 - np.exp(-np.power(x / theta["xc"], theta["n"]))

    def ppf(self, q, theta):
        q = np.clip(np.atleast_1d(np.asarray(q, float)), 0.0, 1.0 - 1e-15)
        return theta["xc"] * np.power(-np.log1p(-q), 1.0 / theta["n"])

    def pdf(self, x, theta):
        x = np.maximum(np.asarray(x, float), 1e-15)
        n, xc = theta["n"], theta["xc"]
        z = np.power(x / xc, n)
        return n / x * z * np.exp(-z)

    def bounds(self, s: DataSummary):
        return {"xc": (s.x_lo * 0.05, s.x_top * 20.0), "n": (0.1, 10.0)}

    def initial_guesses(self, s: DataSummary):
        n = rr_uniformity_from_quantiles(s.x20, s.x80)
        xc = s.x50 / LN2 ** (1.0 / n)
        return [{"xc": xc, "n": n}, {"xc": xc * 1.3, "n": max(0.3, n * 0.7)}]

    def derived(self, theta):
        return {"x50": float(theta["xc"] * LN2 ** (1.0 / theta["n"])), "n": float(theta["n"])}


class KuzRam(DistributionModel):
    """Kuz-Ram's curve, P(x) = 1 - exp[-ln2*(x/x50)^n], fitted to the photos.

    Its two parameters are the median size x50 and the uniformity index n, both found from the measured curve. It
    is the Rosin-Rammler curve written with x50 in place of xc = x50 / ln2^(1/n), so both fit equally well.
    """

    key = "kuz_ram"
    name = "Kuz-Ram"
    formula = "P(x) = 1 - exp[-ln2*(x/x50)^n]"
    params = (
        ParamSpec(
            "x50",
            "Median size x50",
            "m",
            True,
            True,
            "Kuz-Ram's mean fragment size, which it uses as the median (50 % passing)",
        ),
        ParamSpec("n", "Uniformity index n", "", False, True, "Higher n = more uniform fragmentation"),
    )
    references = (
        "Kuznetsov, V.M. (1973). The mean diameter of the fragments formed by blasting rock. "
        "Soviet Mining Science 9, 144-148.",
        "Cunningham, C.V.B. (1983). The Kuz-Ram model for prediction of fragmentation from blasting. "
        "Proc. 1st Int. Symp. on Rock Fragmentation by Blasting, Luleå, 439-453.",
        "Cunningham, C.V.B. (2005). The Kuz-Ram fragmentation model - 20 years on. "
        "Proc. 3rd EFEE World Conference on Explosives and Blasting, Brighton, 201-210.",
    )

    def cdf(self, x, theta):
        x = np.maximum(np.asarray(x, float), 0.0)
        return 1.0 - np.exp(-LN2 * np.power(x / theta["x50"], theta["n"]))

    def ppf(self, q, theta):
        q = np.clip(np.atleast_1d(np.asarray(q, float)), 0.0, 1.0 - 1e-15)
        return theta["x50"] * np.power(-np.log1p(-q) / LN2, 1.0 / theta["n"])

    def pdf(self, x, theta):
        x = np.maximum(np.asarray(x, float), 1e-15)
        n = theta["n"]
        z = LN2 * np.power(x / theta["x50"], n)
        return n / x * z * np.exp(-z)

    def bounds(self, s: DataSummary):
        return {"x50": (s.x_lo * 0.05, s.x_top * 20.0), "n": (0.1, 10.0)}

    def initial_guesses(self, s: DataSummary):
        n = rr_uniformity_from_quantiles(s.x20, s.x80)
        return [{"x50": s.x50, "n": n}, {"x50": s.x50 * 1.2, "n": max(0.3, n * 0.7)}]

    def derived(self, theta):
        x50, n = float(theta["x50"]), float(theta["n"])
        return {"x50": x50, "n": n, "xc": x50 / LN2 ** (1.0 / n)}


class Swebrec(DistributionModel):
    key = "swebrec"
    name = "Swebrec"
    formula = "P(x) = 1 / {1 + [ln(xmax/x) / ln(xmax/x50)]^b},  0 < x < xmax"
    params = (
        ParamSpec("x50", "Median size x50", "m", True, True, "Size with 50 % passing"),
        ParamSpec(
            "xmax",
            "Upper limit xmax",
            "m",
            True,
            True,
            "Size where the fitted curve reaches 100 % passing; it can lie well above the largest rock measured",
        ),
        ParamSpec("b", "Undulation b", "", False, True, "Curve-shape parameter"),
    )
    references = (
        "Ouchterlony, F. (2005). The Swebrec function: linking fragmentation by blasting and crushing. "
        "Mining Technology 114(1), A29-A44.",
    )

    def cdf(self, x, theta):
        x = np.asarray(x, float)
        x50, xmax, b = theta["x50"], theta["xmax"], theta["b"]
        out = np.ones_like(x)
        inside = (x > 0) & (x < xmax)
        ratio = np.log(xmax / x[inside]) / np.log(xmax / x50)
        out[inside] = 1.0 / (1.0 + np.power(ratio, b))
        out[x <= 0] = 0.0
        return out

    def ppf(self, q, theta):
        q = np.clip(np.atleast_1d(np.asarray(q, float)), 1e-15, 1.0)
        x50, xmax, b = theta["x50"], theta["xmax"], theta["b"]
        return xmax * np.exp(-np.log(xmax / x50) * np.power(1.0 / q - 1.0, 1.0 / b))

    def bounds(self, s: DataSummary):
        # xmax must lie above the largest measured fragment, and x50 below it.
        return {
            "x50": (s.x_lo * 0.05, s.x_top * 0.999),
            "xmax": (s.x_top * 1.0001, s.x_top * 50.0),
            "b": (0.05, 50.0),
        }

    def initial_guesses(self, s: DataSummary):
        n = rr_uniformity_from_quantiles(s.x20, s.x80)
        guesses = []
        for f in (1.2, 2.0, 4.0):
            xmax = s.x_top * f
            x50 = min(s.x50, s.x_top * 0.9)
            # Slope matching at x50 with RR (Ouchterlony 2005): b = 2 ln2 ln(xmax/x50) n
            b = float(np.clip(2 * LN2 * np.log(xmax / x50) * n, 0.1, 40.0))
            guesses.append({"x50": x50, "xmax": xmax, "b": b})
        return guesses

    def derived(self, theta):
        return {"x50": float(theta["x50"]), "xmax": float(theta["xmax"]), "b": float(theta["b"])}


class GatesGaudinSchuhmann(DistributionModel):
    key = "ggs"
    name = "Gates-Gaudin-Schuhmann"
    formula = "P(x) = (x/k)^m,  x <= k"
    params = (
        ParamSpec("k", "Size modulus k", "m", True, True, "Size where the power law reaches 100 % passing"),
        ParamSpec("m", "Distribution modulus m", "", False, True, "Slope of the power law in log-log"),
    )
    references = (
        "Schuhmann, R. (1940). Principles of comminution, I - size distribution and surface calculations. "
        "AIME Tech. Publ. 1189.",
    )
    # A power law only describes the fines/middle part of a blasted-rock curve.
    fit_upper_quantile = 0.8

    def cdf(self, x, theta):
        x = np.maximum(np.asarray(x, float), 0.0)
        return np.clip(np.power(x / theta["k"], theta["m"]), 0.0, 1.0)

    def ppf(self, q, theta):
        q = np.clip(np.atleast_1d(np.asarray(q, float)), 0.0, 1.0)
        return theta["k"] * np.power(q, 1.0 / theta["m"])

    def bounds(self, s: DataSummary):
        return {"k": (s.x50 * 1.0001, s.x_top * 50.0), "m": (0.05, 10.0)}

    def initial_guesses(self, s: DataSummary):
        span = np.log(max(s.x80, 1e-12) / max(s.x20, 1e-12))
        m = float(np.clip(np.log(4.0) / span, 0.1, 5.0)) if span > 1e-9 else 0.8
        k = s.x80 / 0.8 ** (1.0 / m)
        return [{"k": k, "m": m}, {"k": k * 1.5, "m": m * 1.3}]

    def derived(self, theta):
        return {"x50": float(theta["k"] * 0.5 ** (1.0 / theta["m"])), "m": float(theta["m"])}


class TwoComponentModel(DistributionModel):
    key = "tcm"
    name = "TCM (two-component)"
    formula = "P(x) = 1 - (1-Fc)*exp[-(x/a)^b] - Fc*exp[-(x/c)^d]"
    params = (
        ParamSpec(
            "a", "Coarse characteristic size a", "m", True, True, "Rosin-Rammler xc of the coarse part"
        ),
        ParamSpec("b", "Coarse uniformity b", "", False, True, "Rosin-Rammler n of the coarse part"),
        ParamSpec(
            "Fc", "Fines fraction Fc", "fraction", False, False, "Share of rock broken in the crushed zone"
        ),
        ParamSpec("c", "Fines characteristic size c", "m", True, True, "Rosin-Rammler xc of the fines"),
        ParamSpec("d", "Fines uniformity d", "", False, True, "Rosin-Rammler n of the fines"),
    )
    references = (
        "Djordjevic, N. (1999). Two-component model of blast fragmentation. Proc. 6th Int. Symp. Rock "
        "Fragmentation by Blasting (Fragblast-6), Johannesburg, 213-219.",
    )
    # Photos cannot resolve the crushed-zone fines, so c and d are fixed unless sieving data is supplied.
    default_fixed = {"c": 0.002, "d": 0.8}

    def cdf(self, x, theta):
        x = np.maximum(np.asarray(x, float), 0.0)
        fc = float(np.clip(theta["Fc"], 0.0, 1.0))
        coarse = np.exp(-np.power(x / theta["a"], theta["b"]))
        fines = np.exp(-np.power(x / theta["c"], theta["d"]))
        return 1.0 - (1.0 - fc) * coarse - fc * fines

    def pdf(self, x, theta):
        x = np.maximum(np.asarray(x, float), 1e-15)
        fc = float(np.clip(theta["Fc"], 0.0, 1.0))
        za = np.power(x / theta["a"], theta["b"])
        zc = np.power(x / theta["c"], theta["d"])
        return (1 - fc) * theta["b"] / x * za * np.exp(-za) + fc * theta["d"] / x * zc * np.exp(-zc)

    def bounds(self, s: DataSummary):
        return {
            "a": (s.x_lo * 0.1, s.x_top * 20.0),
            "b": (0.1, 10.0),
            "Fc": (0.0, 0.95),
            "c": (1e-6, max(s.x_lo, 1e-5)),
            "d": (0.1, 5.0),
        }

    def initial_guesses(self, s: DataSummary):
        fc0 = float(np.clip(s.p_lo * 0.8, 0.0, 0.6))
        n = rr_uniformity_from_quantiles(s.x20, s.x80)
        a = s.x50 / np.log(2.0) ** (1.0 / n)
        return [
            {"a": a, "b": n, "Fc": fc0, "c": min(0.002, s.x_lo * 0.5), "d": 0.8},
            {"a": a * 1.2, "b": n * 1.2, "Fc": fc0 * 0.5, "c": min(0.001, s.x_lo * 0.3), "d": 1.0},
        ]

    def derived(self, theta):
        out = super().derived(theta)
        out.update({"a": float(theta["a"]), "b": float(theta["b"]), "Fc": float(theta["Fc"])})
        return out


MODELS: dict[str, DistributionModel] = {
    m.key: m for m in (RosinRammler(), KuzRam(), Swebrec(), GatesGaudinSchuhmann(), TwoComponentModel())
}


def get_model(key: str) -> DistributionModel:
    try:
        return MODELS[key]
    except KeyError as exc:
        raise KeyError(f"Unknown distribution model '{key}'. Available: {', '.join(MODELS)}") from exc


@dataclass
class FitResult:
    model: str
    name: str
    params: dict[str, float]
    fixed: dict[str, float]
    derived: dict[str, float]
    rmse: float
    r2: float
    ks: float
    n_points: int
    x_range: tuple[float, float]
    method: str
    success: bool
    message: str = ""
    warnings: list[str] = field(default_factory=list)
    rank: int | None = None  # 1 = fits the measured curve best (set by core.results.judge_fits)

    def theta(self) -> dict[str, float]:
        return {**self.params, **self.fixed}

    def to_dict(self) -> dict:
        d = asdict(self)
        d["x_range"] = list(self.x_range)
        return d


def _failed(model: DistributionModel, method: str, msg: str, fixed: dict[str, float]) -> FitResult:
    return FitResult(
        model=model.key,
        name=model.name,
        params={},
        fixed=fixed,
        derived={},
        rmse=float("nan"),
        r2=float("nan"),
        ks=float("nan"),
        n_points=0,
        x_range=(float("nan"), float("nan")),
        method=method,
        success=False,
        message=msg,
    )


class _Space:
    """Maps between the free-parameter vector u (log for log-params) and the full theta dict."""

    def __init__(self, model: DistributionModel, s: DataSummary, fixed: dict[str, float]):
        self.model = model
        self.fixed = fixed
        self.specs = [p for p in model.params if p.name not in fixed]
        b = model.bounds(s)
        lo, hi = [], []
        for p in self.specs:
            a, z = b[p.name]
            if p.log:
                a, z = np.log(a), np.log(z)
            lo.append(a)
            hi.append(z)
        self.lo = np.array(lo, float)
        self.hi = np.array(hi, float)
        if np.any(self.hi <= self.lo):  # degenerate data: widen minimally
            self.hi = np.maximum(self.hi, self.lo + 1e-6)

    def to_theta(self, u: np.ndarray) -> dict[str, float]:
        theta = dict(self.fixed)
        for p, v in zip(self.specs, u, strict=True):
            theta[p.name] = float(np.exp(v)) if p.log else float(v)
        return theta

    def to_u(self, theta: dict[str, float]) -> np.ndarray:
        u = []
        for p in self.specs:
            v = theta[p.name]
            u.append(np.log(max(v, 1e-300)) if p.log else v)
        u = np.array(u, float)
        span = self.hi - self.lo
        return np.clip(u, self.lo + 1e-6 * span, self.hi - 1e-6 * span)

    def random(self, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(self.lo, self.hi)


def _select_points(
    model: DistributionModel,
    sizes: np.ndarray,
    passing: np.ndarray,
    x_min: float | None,
    x_max: float | None,
    weights: np.ndarray | None,
):
    x = np.asarray(sizes, float)
    p = np.asarray(passing, float)
    w = np.ones_like(x) if weights is None else np.asarray(weights, float)
    ok = np.isfinite(x) & np.isfinite(p) & (x > 0) & np.isfinite(w) & (w > 0)
    x, p, w = x[ok], np.clip(p[ok], 0.0, 1.0), w[ok]
    order = np.argsort(x)
    x, p, w = x[order], p[order], w[order]
    if x.size == 0:
        return x, p, w, None
    s_full = summarize(x[p < 0.999] if np.any(p < 0.999) else x, p[p < 0.999] if np.any(p < 0.999) else p)
    sel = np.ones_like(x, bool)
    if x_min is not None:
        sel &= x >= x_min * (1 - 1e-9)
    if x_max is not None:
        sel &= x <= x_max * (1 + 1e-9)
    # keep points up to (and including) the first one that reaches ~P99
    reached = np.nonzero(p >= 0.99)[0]
    if reached.size:
        sel &= np.arange(x.size) <= reached[0]
    sel &= p > 1e-4
    if model.fit_upper_quantile < 0.99:
        sel &= p <= model.fit_upper_quantile + 0.02
    return x[sel], p[sel], w[sel], s_full


def _pred(model, theta, x, x0: float | None):
    """Model CDF, or its conditional form above ``x0`` (left-truncated curve)."""
    f = model.cdf(x, theta)
    if x0 is None:
        return f
    f0 = float(model.cdf(np.array([x0]), theta)[0])
    return (f - f0) / max(1.0 - f0, 1e-12)


def curve_metrics(model, theta, x, p, x0: float | None = None) -> tuple[float, float, float]:
    """RMSE, R^2 and KS distance of ``model`` against curve points (conditional above ``x0`` when given)."""
    return _metrics(model, theta, np.asarray(x, float), np.asarray(p, float), x0)


def _metrics(model, theta, x, p, x0: float | None = None):
    pred = _pred(model, theta, x, x0)
    res = pred - p
    rmse = float(np.sqrt(np.mean(res**2))) if res.size else float("nan")
    ss_tot = float(np.sum((p - p.mean()) ** 2)) if res.size else 0.0
    r2 = float(1 - np.sum(res**2) / ss_tot) if ss_tot > 0 else float("nan")
    ks = float(np.max(np.abs(res))) if res.size else float("nan")
    return rmse, r2, ks


def resolve_fixed(model: DistributionModel, fixed: dict[str, float] | None) -> dict[str, float]:
    """``None`` -> the model's default fixed parameters; ``{}`` -> everything free."""
    if fixed is None:
        return dict(model.default_fixed)
    return {k: float(v) for k, v in fixed.items() if k in model.param_names}


def fit_curve(
    model: DistributionModel,
    sizes,
    passing,
    *,
    x_min: float | None = None,
    x_max: float | None = None,
    fixed: dict[str, float] | None = None,
    weights=None,
    n_starts: int = 8,
    seed: int = 0,
    truncate_at: float | None = None,
) -> FitResult:
    """Least-squares fit of ``model`` to a measured cumulative curve (sizes in m, passing 0-1).

    With ``truncate_at`` = x0 the curve is read as the distribution *conditional on size >= x0*
    (resolved fragments only) and fitted with (F(x) - F(x0)) / (1 - F(x0)); the fitted model then
    extrapolates the fines below x0.
    """
    fixed_d = resolve_fixed(model, fixed)
    x, p, w, s = _select_points(model, sizes, passing, x_min, x_max, weights)
    n_free = len([q for q in model.params if q.name not in fixed_d])
    if s is None or x.size < n_free + 1:
        return _failed(model, "lsq", f"not enough curve points to fit ({x.size})", fixed_d)

    space = _Space(model, s, fixed_d)
    sw = np.sqrt(w / w.mean())
    rng = np.random.default_rng(seed)

    def residual(u):
        th = space.to_theta(u)
        return sw * (_pred(model, th, x, truncate_at) - p)

    starts = [space.to_u({**g, **fixed_d}) for g in model.initial_guesses(s)]
    while len(starts) < n_starts:
        starts.append(space.random(rng))

    best = None
    for u0 in starts:
        try:
            r = least_squares(residual, u0, bounds=(space.lo, space.hi), method="trf", max_nfev=300 * len(u0))
        except (ValueError, FloatingPointError):
            continue
        if not np.all(np.isfinite(r.fun)):
            continue
        if best is None or r.cost < best.cost:
            best = r
    if best is None:
        return _failed(model, "lsq", "optimizer failed from every start", fixed_d)

    theta = space.to_theta(best.x)
    rmse, r2, ks = _metrics(model, theta, x, p, truncate_at)
    free = {k: v for k, v in theta.items() if k not in fixed_d}
    warnings = []
    at_bound = np.isclose(best.x, space.lo, atol=1e-6) | np.isclose(best.x, space.hi, atol=1e-6)
    for spec, flag in zip(space.specs, at_bound, strict=True):
        if flag:
            warnings.append(f"{spec.name} reached a fitting bound; the value is poorly determined.")
    return FitResult(
        model=model.key,
        name=model.name,
        params=free,
        fixed=fixed_d,
        derived=model.derived(theta),
        rmse=rmse,
        r2=r2,
        ks=ks,
        n_points=int(x.size),
        x_range=(float(x.min()), float(x.max())),
        method="lsq" if truncate_at is None else "lsq_truncated",
        success=bool(best.success or best.status > 0),
        message=str(best.message),
        warnings=warnings,
    )


def fit_fragments_mle(
    model: DistributionModel,
    sizes,
    weights,
    *,
    x_min: float,
    fixed: dict[str, float] | None = None,
    curve: tuple[np.ndarray, np.ndarray] | None = None,
    n_starts: int = 6,
    seed: int = 0,
) -> FitResult:
    """Left-truncated weighted maximum likelihood on fragment sizes (weights = area or HT*area).

    ``curve`` (sizes, passing) is used for initial guesses and to report RMSE/R^2/KS.
    """
    fixed_d = resolve_fixed(model, fixed)
    xs = np.asarray(sizes, float)
    ws = np.asarray(weights, float)
    ok = np.isfinite(xs) & np.isfinite(ws) & (ws > 0) & (xs >= x_min)
    xs, ws = xs[ok], ws[ok]
    n_free = len([q for q in model.params if q.name not in fixed_d])
    if xs.size < max(5, n_free + 2):
        return _failed(model, "mle", f"not enough fragments above X_min ({xs.size})", fixed_d)
    ws = ws / ws.sum()

    if curve is not None:
        cx, cp = np.asarray(curve[0], float), np.asarray(curve[1], float)
    else:  # empirical weighted CDF of the fragments themselves
        order = np.argsort(xs)
        cx, cp = xs[order], np.cumsum(ws[order])
    s = summarize(cx, cp)
    space = _Space(model, s, fixed_d)
    rng = np.random.default_rng(seed)

    def nll(u):
        th = space.to_theta(u)
        dens = model.pdf(xs, th)
        tail = 1.0 - float(model.cdf(np.array([x_min]), th)[0])
        if tail <= 1e-12 or np.any(~np.isfinite(dens)):
            return 1e12
        return float(-np.sum(ws * (np.log(np.maximum(dens, 1e-300)) - np.log(tail))))

    starts = []
    lsq = fit_curve(model, cx, cp, x_min=x_min, fixed=fixed_d) if curve is not None else None
    if lsq is not None and lsq.success:
        starts.append(space.to_u(lsq.theta()))
    starts += [space.to_u({**g, **fixed_d}) for g in model.initial_guesses(s)]
    while len(starts) < n_starts:
        starts.append(space.random(rng))

    best = None
    for u0 in starts:
        r = minimize(nll, u0, method="L-BFGS-B", bounds=list(zip(space.lo, space.hi, strict=True)))
        if np.isfinite(r.fun) and (best is None or r.fun < best.fun):
            best = r
    if best is None:
        return _failed(model, "mle", "optimizer failed from every start", fixed_d)
    theta = space.to_theta(best.x)
    sel = (cx >= x_min) & (cp > 1e-4) & (cp < 0.999)
    rmse, r2, ks = _metrics(model, theta, cx[sel], cp[sel]) if np.any(sel) else (np.nan,) * 3
    return FitResult(
        model=model.key,
        name=model.name,
        params={k: v for k, v in theta.items() if k not in fixed_d},
        fixed=fixed_d,
        derived=model.derived(theta),
        rmse=float(rmse),
        r2=float(r2),
        ks=float(ks),
        n_points=int(xs.size),
        x_range=(float(x_min), float(xs.max())),
        method="mle",
        success=bool(best.success),
        message=str(best.message),
    )
