"""Exports: tables, CSV, Excel workbook, JSON bundle and the SVG grading chart."""

from __future__ import annotations

import csv
import io
import json
import math
import re
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta, timezone
from html import escape
from typing import Any

import numpy as np
import xlsxwriter
from sqlmodel import Session

from . import __version__
from .db import Analysis, Image, Project, Site, utcnow
from .distributions import get_model
from .sensors import list_records
from .services import jsonable, project_results
from .settings import canonical_hash
from .storage import Storage

MODEL_NAMES = {
    "swebrec": "Swebrec",
    "rosin_rammler": "Rosin-Rammler",
    "ggs": "Gates-Gaudin-Schuhmann",
    "tcm": "Two-component (TCM)",
    "kuz_ram": "Kuz-Ram",
}
# The web app's chart colours (frontend/src/theme.ts), validated there for colour vision.
MODEL_COLORS = {
    "swebrec": "#257de0",
    "rosin_rammler": "#f47230",
    "ggs": "#00b894",
    "tcm": "#f2a600",
    "kuz_ram": "#ee7fac",
}
INK = "#2e3236"
INK_2 = "#5e6663"
INK_3 = "#8b938f"
GRID_MAJOR = "#b9cdbf"
GRID_MINOR = "#e1e9e3"
SUNKEN = "#e6eae6"

SIZE_METRICS = {
    "minor": "ellipse minor axis (close to the sieve size)",
    "ecd": "equivalent circle diameter",
    "feret_min": "minimum Feret diameter",
    "feret_max": "maximum Feret diameter",
    "major": "ellipse major axis",
}
FINES_METHODS = {
    "local_delesse": "local Delesse: unresolved rock counted as finer, region by region",
    "resolved": "resolved fragments only (no fines estimate)",
    "model": "extrapolated with the primary model",
    "manual": "manual fines factor",
}
MERGE_MODES = {
    "pooled": "all fragments pooled by measured area",
    "equal": "each photo counted equally",
    "weighted": "photos weighted by their weight (for example tonnes)",
}


class Units:
    """Display units for sizes: millimetres or inches (areas stay in m^2)."""

    def __init__(self, name: str = "mm") -> None:
        self.name = "in" if name == "in" else "mm"
        self.factor = 1 / 0.0254 if self.name == "in" else 1000.0

    def size(self, m: float | None) -> float | None:
        """Metres -> display unit, or None."""
        return None if not _finite(m) else float(m) * self.factor

    def number(self, m: float | None) -> str:
        """Size in metres as a number string in the display unit (no unit), as the web app shows it."""
        v = self.size(m)
        if v is None:
            return "-"
        # inches are coarse: keep a decimal below 100 in (below 10 mm in millimetres)
        return f"{v:,.1f}" if abs(v) < (100 if self.name == "in" else 10) else f"{v:,.0f}"

    def text(self, m: float | None) -> str:
        v = self.number(m)
        return v if v == "-" else f"{v} {self.name}"

    @property
    def xlsx_format(self) -> str:
        return "[<1]0.00;[<100]0.0;#,##0" if self.name == "in" else "[<10]0.0;#,##0"


def _finite(v) -> bool:
    return v is not None and isinstance(v, (int, float)) and math.isfinite(v)


def pct(f: float | None, digits: int | None = None) -> str:
    """Fraction 0-1 as a percentage, as the web app shows it."""
    if not _finite(f):
        return "-"
    v = float(f) * 100
    d = digits if digits is not None else (1 if abs(v) < 10 and v != 0 else 0)
    return f"{v:.{d}f}%"


def num(v: float | None, digits: int = 2) -> str:
    return "-" if not _finite(v) else f"{float(v):,.{digits}f}"


def parse_time(v) -> datetime | None:
    if v is None or v == "":
        return None
    t = v if isinstance(v, datetime) else datetime.fromisoformat(str(v))
    return t if t.tzinfo else t.replace(tzinfo=UTC)


def local_time(v, offset_min: int = 0) -> datetime | None:
    """A stored (UTC) time as a naive local time, for spreadsheets."""
    t = parse_time(v)
    return None if t is None else t.astimezone(timezone(timedelta(minutes=offset_min))).replace(tzinfo=None)


def zone_label(offset_min: int = 0) -> str:
    if not offset_min:
        return "UTC"
    sign = "+" if offset_min > 0 else "-"
    h, m = divmod(abs(offset_min), 60)
    return f"UTC{sign}{h}" + (f":{m:02d}" if m else "")


def time_text(v, offset_min: int = 0, with_time: bool = True) -> str:
    t = local_time(v, offset_min)
    if t is None:
        return "-"
    day = f"{t.day} {t:%b %Y}"
    return f"{day}, {t:%H:%M}" if with_time else day


def model_name(key: str) -> str:
    return MODEL_NAMES.get(key, key.replace("_", " ").capitalize())


M = {"top": 30, "right": 22, "bottom": 46, "left": 50}
FONT = "Barlow, 'Segoe UI', Arial, sans-serif"


@dataclass
class Line:
    """A curve on the size grid (shares passing, None where it has no value)."""

    label: str
    color: str
    values: list[float | None]
    model: bool = False  # solid over the measured range, dashed where extrapolated (fitted models)


@dataclass
class Points:
    label: str
    sizes: list[float]  # display units
    values: list[float]


@dataclass
class ReadOff:
    label: str
    size: float  # display units
    passing: float


@dataclass
class Threshold:
    label: str
    size: float  # display units


@dataclass
class ChartData:
    sizes: list[float]  # display units
    measured: list[float | None]
    unit: str
    x_min: float | None = None  # measured range, display units
    x_max: float | None = None
    lines: list[Line] = field(default_factory=list)
    band: tuple[list[float | None], list[float | None]] | None = None
    points: list[Points] = field(default_factory=list)
    readoffs: list[ReadOff] = field(default_factory=list)
    thresholds: list[Threshold] = field(default_factory=list)


def _ok(v) -> bool:
    return v is not None and math.isfinite(v)


def snap_down_125(v: float) -> float:
    e = math.floor(math.log10(v))
    m = v / 10**e
    return (5 if m >= 5 else 2 if m >= 2 else 1) * 10**e


def snap_up_125(v: float) -> float:
    e = math.floor(math.log10(v))
    m = v / 10**e
    return (1 if m <= 1 + 1e-9 else 2 if m <= 2 + 1e-9 else 5 if m <= 5 + 1e-9 else 10) * 10**e


def domain_of(values: list[float | None]) -> tuple[float, float]:
    """Sizes to cover, widened a little and snapped to 1-2-5 steps (as the web app's chart)."""
    vals = [v for v in values if _ok(v) and v > 0]
    if not vals:
        return 1.0, 1000.0
    return snap_down_125(min(vals) / 1.6), snap_up_125(max(vals) * 1.4)


def size_domain(d: ChartData) -> tuple[float, float]:
    """The measured range, read-offs, sieve sizes and largest fragment."""
    vals = [s for s, p in zip(d.sizes, d.measured, strict=False) if _ok(p)]
    vals += [r.size for r in d.readoffs] + [d.x_min, d.x_max] + [s for p in d.points for s in p.sizes]
    return domain_of(vals)


def log_ticks(lo: float, hi: float) -> list[tuple[float, bool, bool]]:
    """(value, major, labelled) for the 1...9 x 10^k lines between lo and hi."""
    out = []
    e0, e1 = math.floor(math.log10(lo)), math.ceil(math.log10(hi))
    wide = e1 - e0 > 4
    for e in range(e0, e1 + 1):
        for k in range(1, 10):
            v = k * 10**e
            if lo * (1 - 1e-9) <= v <= hi * (1 + 1e-9):
                out.append((v, k == 1, k == 1 or (not wide and k in (2, 5))))
    return out


def tick_label(v: float) -> str:
    v = float(f"{v:.3g}")
    return f"{v:,.0f}" if v >= 1 else f"{v:g}"


def _fmt(v: float) -> str:
    return f"{v:.1f}".rstrip("0").rstrip(".")


def grading_svg(d: ChartData, *, title: str, width: int = 720, height: int = 380) -> str:
    iw, ih = width - M["left"] - M["right"], height - M["top"] - M["bottom"]
    lo, hi = size_domain(d)
    l0, l1 = math.log10(lo), math.log10(hi)
    X = lambda v: iw * (math.log10(v) - l0) / (l1 - l0)  # noqa: E731
    Y = lambda p: ih * (1 - min(max(p, 0.0), 1.0))  # noqa: E731
    in_domain = [lo * 0.999 <= s <= hi * 1.001 for s in d.sizes]

    def in_range(s: float) -> bool:
        return (d.x_min is None or s >= d.x_min * 0.999) and (d.x_max is None or s <= d.x_max * 1.001)

    def path(values, keep=lambda i: True) -> str:
        parts, pen = [], False
        for i, s in enumerate(d.sizes):
            v = values[i] if i < len(values) else None
            if _ok(v) and in_domain[i] and keep(i):
                parts.append(f"{'L' if pen else 'M'}{_fmt(X(s))},{_fmt(Y(v))}")
                pen = True
            else:
                pen = False
        return "".join(parts)

    o: list[str] = []
    add = o.append
    add(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{escape(title)}" font-family="{FONT}" class="chart">'
    )
    add(f"<title>{escape(title)}</title>")
    add(f'<g transform="translate({M["left"]},{M["top"]})">')
    # log-cycle paper
    ticks = log_ticks(lo, hi)
    for v, major, _ in ticks:
        x = _fmt(X(v))
        add(
            f'<line x1="{x}" x2="{x}" y1="0" y2="{ih}" stroke="{GRID_MAJOR if major else GRID_MINOR}" '
            'stroke-width="1" shape-rendering="crispEdges"/>'
        )
    for k in range(11):
        y = _fmt(Y(k / 10))
        add(
            f'<line x1="0" x2="{iw}" y1="{y}" y2="{y}" stroke="{GRID_MAJOR if k == 5 else GRID_MINOR}" '
            'stroke-width="1" shape-rendering="crispEdges"/>'
        )
    # below the smallest measurable size the curve is an estimate
    if _ok(d.x_min) and d.x_min > lo:
        xm = _fmt(X(min(d.x_min, hi)))
        add(f'<rect x="0" y="0" width="{xm}" height="{ih}" fill="{SUNKEN}" opacity="0.6"/>')
        add(f'<line x1="{xm}" x2="{xm}" y1="0" y2="{ih}" stroke="{INK_3}" stroke-width="1"/>')
        add(
            f'<text x="6" y="14" font-size="12" fill="{INK_2}">Estimated below {_size(d.x_min, d.unit)}</text>'
        )
    for t in d.thresholds:
        if lo <= t.size <= hi:
            x = X(t.size)
            text = f"{t.label} {_size(t.size, d.unit)}"
            left = x - 4 - 6.2 * len(text) > 60
            add(f'<line x1="{_fmt(x)}" x2="{_fmt(x)}" y1="0" y2="{ih}" stroke="{INK_3}" stroke-width="1"/>')
            add(
                f'<text x="{_fmt(x - 4 if left else x + 4)}" y="-8" font-size="12" fill="{INK_2}" '
                f'text-anchor="{"end" if left else "start"}">{escape(text)}</text>'
            )
    if d.band:
        lower, upper = d.band
        idx = [i for i in range(len(d.sizes)) if in_domain[i] and _ok(lower[i]) and _ok(upper[i])]
        if len(idx) > 1:
            top = [f"{_fmt(X(d.sizes[i]))},{_fmt(Y(upper[i]))}" for i in idx]
            bottom = [f"{_fmt(X(d.sizes[i]))},{_fmt(Y(lower[i]))}" for i in reversed(idx)]
            add(f'<path d="M{"L".join(top + bottom)}Z" fill="rgba(46,50,54,0.10)"/>')
    # models: solid over the measured range, dashed where extrapolated
    rng = [in_range(s) for s in d.sizes]
    for ln in d.lines:
        style = (
            f'fill="none" stroke="{ln.color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"'
        )
        if ln.model:

            def outside(i: int) -> bool:
                return not rng[i] or (i > 0 and not rng[i - 1]) or (i < len(rng) - 1 and not rng[i + 1])

            add(f'<path d="{path(ln.values, lambda i: rng[i])}" {style}/>')
            add(f'<path d="{path(ln.values, outside)}" {style} stroke-dasharray="5 4"/>')
        else:
            add(f'<path d="{path(ln.values)}" {style}/>')
    add(
        f'<path d="{path(d.measured)}" fill="none" stroke="{INK}" stroke-width="2.25" '
        'stroke-linecap="round" stroke-linejoin="round"/>'
    )
    for p in d.points:
        pts = [(X(s), Y(v)) for s, v in zip(p.sizes, p.values, strict=False) if lo <= s <= hi and _ok(v)]
        if len(pts) > 1:
            add(
                f'<path d="M{"L".join(f"{_fmt(x)},{_fmt(y)}" for x, y in pts)}" fill="none" stroke="{INK_2}" '
                'stroke-width="1"/>'
            )
        for x, y in pts:
            add(
                f'<rect x="{_fmt(x - 4)}" y="{_fmt(y - 4)}" width="8" height="8" fill="#ffffff" stroke="{INK}" '
                'stroke-width="1.5"/>'
            )
    for r in d.readoffs:
        if not (lo <= r.size <= hi):
            continue
        px, py = X(r.size), Y(r.passing)
        add(
            f'<path d="M0,{_fmt(py)}H{_fmt(px)}V{ih}" fill="none" stroke="{INK}" stroke-width="1" '
            'stroke-dasharray="3 3"/>'
        )
        add(f'<circle cx="{_fmt(px)}" cy="{_fmt(py)}" r="4" fill="{INK}" stroke="#ffffff" stroke-width="2"/>')
        add(
            f'<text x="{_fmt(px + 8)}" y="{_fmt(py + 16)}" font-size="13" font-weight="600" fill="{INK}">'
            f"{escape(r.label)} {_size(r.size, d.unit)}</text>"
        )
    # axes
    add(f'<line x1="0" x2="{iw}" y1="{ih}" y2="{ih}" stroke="{INK_3}" stroke-width="1"/>')
    for v, _, labelled in ticks:
        if labelled:
            add(
                f'<text x="{_fmt(X(v))}" y="{ih + 18}" font-size="12" fill="{INK_2}" text-anchor="middle">'
                f"{tick_label(v)}</text>"
            )
    for k in range(0, 11, 2):
        add(
            f'<text x="-8" y="{_fmt(Y(k / 10) + 4)}" font-size="12" fill="{INK_2}" text-anchor="end">{k * 10}</text>'
        )
    add(
        f'<text x="{iw}" y="{ih + 38}" font-size="12" fill="{INK_2}" text-anchor="end">'
        f"Size ({d.unit}), log scale</text>"
    )
    add(f'<text x="{-M["left"] + 4}" y="-14" font-size="12" fill="{INK_2}">Passing (%)</text>')
    add("</g></svg>")
    return "".join(o)


def _size(v: float, unit: str) -> str:
    """A display-unit size as the web app writes it."""
    small = 100 if unit == "in" else 10
    return f"{v:,.1f} {unit}" if abs(v) < small else f"{v:,.0f} {unit}"


QUANTILES = ("P50", "P80")


@dataclass
class Col:
    header: str
    kind: str = "text"  # text | int | num | num3 | size | pct | time | bool
    width: float = 12


@dataclass
class Table:
    name: str
    cols: list[Col]
    rows: list[list[Any]]
    notes: list[str] = field(default_factory=list)


@dataclass
class Item:
    """One labelled value of a summary list."""

    label: str
    value: Any
    kind: str = "text"
    note: str = ""


def units_of(b: dict) -> Units:
    return Units(b["settings"]["report"]["units"])


def _primary_text(res: dict | None, fit: dict) -> str:
    """The primary model as the run settings chose it: by name, or automatically as the best fit."""
    auto = fit["primary_model"] == "best"
    if res is None:
        return "The best-fitting model" if auto else model_name(fit["primary_model"])
    name = model_name(res["primary"]) if res["primary"] else "-"
    return f"{name} (best fit, chosen automatically)" if auto and res["primary"] == res.get("best") else name


def _primary_first(res: dict) -> list[str]:
    keys = list(res["fits"])
    return sorted(keys, key=lambda k: (k != res["primary"], keys.index(k)))


# --- summary lists ---------------------------------------------------------------------------------------


def project_items(b: dict, u: Units) -> list[Item]:
    st, bl = b["settings"], b["project"]
    res = b["results"]
    off = b.get("tz_offset_min", 0)
    left_out = "; ".join(f"{s['filename']} ({s['reason'].lower()})" for s in b["skipped"]) or "None"
    fit = st["fit"]
    return [
        Item("Project", bl["name"]),
        Item("Site", (bl.get("site") or {}).get("name") or "-"),
        Item("Date", local_time(bl.get("dated_at"), off), "time"),
        Item("Location", bl.get("location") or "-"),
        Item("Photos merged", len(b["photos"]), "int"),
        Item("Photos left out", left_out),
        Item("Merging", MERGE_MODES.get(st["merge"]["mode"], st["merge"]["mode"])),
        Item("Size of a fragment", SIZE_METRICS.get(st["psd"]["size_metric"], st["psd"]["size_metric"])),
        Item(
            "Curve by",
            # the local Delesse curve is by area whatever the weighting setting
            "projected area (mass taken as proportional to area)"
            if st["psd"]["weighting"] == "area" or st["psd"]["fines"] == "local_delesse"
            else "ellipsoid volume",
        ),
        Item("Fines", FINES_METHODS.get(st["psd"]["fines"], st["psd"]["fines"])),
        Item("Primary model", _primary_text(res, fit)),
        Item(
            "Fitting",
            "least squares on the measured curve"
            if fit["method"] == "lsq"
            else "maximum likelihood on the fragments",
        ),
        Item("Sizes in", "millimetres" if u.name == "mm" else "inches"),
        Item("Times in", zone_label(off)),
    ]


def indicator_items(b: dict, u: Units) -> list[Item]:
    res = b["results"]
    if res is None:
        return []
    rep = b["settings"]["report"]
    src = lambda v: "" if v["source"] == "measured" else f"from the {model_name(res['primary'])} model"  # noqa: E731
    area = sum(p["area_m2"] or 0 for p in b["photos"])
    c = res["curve"]
    return [
        Item(f"Fines: finer than {u.text(rep['fines_m'])}", res["fines"]["value"], "pct", src(res["fines"])),
        Item("Area analysed (m²)", area, "num"),
        Item(
            "Measured range",
            f"{u.text(c['x_min'])} to {u.text(c['x_max'])}",
            "text",
            "outside it, sizes come from the primary model",
        ),
    ]


def audit_items(b: dict) -> list[Item]:
    off = b.get("tz_offset_min", 0)
    engines = sorted({p["engine"] for p in b["photos"]})
    models = sorted({p["model_sha"] for p in b["photos"] if p["model_sha"]})
    code = sorted({p["code_version"] for p in b["photos"] if p["code_version"]})
    return [
        Item("Exported", local_time(b["generated_at"], off), "time"),
        Item("Granulo version", b["granulo_version"]),
        Item("Detection engines", ", ".join(engines) or "-"),
        Item("Detection models (SHA-256)", ", ".join(models) or "-"),
        Item("Analysed with Granulo", ", ".join(code) or "-"),
        Item("Settings (SHA-256)", b["settings_hash"]),
    ]


# --- tables -----------------------------------------------------------------------------------------------


def sizes_table(b: dict, u: Units) -> Table:
    res = b["results"]
    band = res.get("band") or {}
    ci = band.get("size_ci") or {}
    level = round(100 * band.get("level", 0.9))
    cols = [Col("Size", "text", 10), Col(f"Value ({u.name})", "size", 12), Col("From", "text", 26)]
    if ci:
        cols += [Col(f"{level}% range: low ({u.name})", "size", 16), Col(f"high ({u.name})", "size", 12)]
    rows = []
    for k in (*QUANTILES, "Mean size"):
        v = res["mean"] if k == "Mean size" else res["sizes"][k]
        frm = {"measured": "measured curve", "model": f"{model_name(res['primary'])} model"}.get(
            v["source"], "-"
        )
        row = [k, u.size(v["value"]), frm]
        if ci:
            lo, hi = (ci.get(k) or [None, None])[:2]
            row += [u.size(lo), u.size(hi)]
        rows.append(row)
    notes = ["The mean size is by mass: the average size over the whole curve."]
    if ci:
        notes.append(
            f"The range is the {level}% bootstrap range over the photos: how much P-values move "
            "when other photos of the same rock are taken."
        )
    return Table("Characteristic sizes", cols, rows, notes)


def _by_rank(res: dict) -> list[str]:
    """Fitted models, best fit first; those that failed last."""
    keys = list(res["fits"])
    return sorted(keys, key=lambda k: (res["fits"][k].get("rank") or len(keys) + 1, keys.index(k)))


def fits_table(b: dict, u: Units) -> Table:
    res = b["results"]
    cols = [
        Col("Model", "text", 24),
        Col("Rank", "int", 7),
        Col("Primary", "bool", 9),
        Col("Parameters", "text", 54),
        Col("R²", "num3", 8),
        Col("RMSE (passing)", "pct", 14),
        Col("KS distance", "num3", 11),
        Col("Points fitted", "int", 9),
        Col("Note", "text", 40),
    ]
    rows = []
    for key in _by_rank(res):
        f = res["fits"][key]
        note = "; ".join(f.get("warnings") or []) if f["success"] else (f.get("message") or "Fit failed")
        rows.append(
            [
                model_name(key),
                f.get("rank"),
                key == res["primary"],
                _params_text(key, f, u) if f["success"] else "-",
                f["r2"] if f["success"] else None,
                f["rmse"] if f["success"] else None,
                f["ks"] if f["success"] else None,
                f["n_points"],
                note,
            ]
        )
    return Table(
        "Fitted models",
        cols,
        rows,
        [
            "Every model is judged on the same points of the measured curve, from the smallest resolved size up "
            "to 99% passing. Rank 1 fits best (lowest RMSE).",
            "RMSE is the root-mean-square difference in share passing.",
            "Kuz-Ram here is Kuz-Ram's curve fitted to the photos (the same curve as Rosin-Rammler, written with "
            "the median x50).",
        ],
    )


def _params_text(key: str, f: dict, u: Units) -> str:
    try:
        specs = {p.name: p for p in get_model(key).params}
    except KeyError:
        specs = {}
    parts = []
    for name, v in {**f["params"], **f.get("fixed", {})}.items():
        p = specs.get(name)
        label = name if p is None else p.label
        if p is not None and p.is_size:
            text = u.text(v)
        elif p is not None and p.unit == "fraction":
            text = pct(v)
        else:
            text = num(v, 3)
        parts.append(f"{label} {text}" + (" (fixed)" if name in f.get("fixed", {}) else ""))
    return ", ".join(parts)


def curve_domain(b: dict, u: Units) -> tuple[float, float]:
    """Sizes (display units) the curve table covers: the web app's chart range, plus the fines size;
    far below it only the models have values, and those mean little."""
    res, rep = b["results"], b["settings"]["report"]
    c = res["curve"]
    vals = [s for s, p in zip(c["sizes"], c["passing"], strict=False) if p is not None]
    vals += [c["x_min"], c["x_max"], rep["fines_m"]]
    vals += [res["sizes"][k]["value"] for k in ("P50", "P80")] + [
        s for r in b["reference"] for s in r["sizes"]
    ]
    return domain_of([u.size(v) for v in vals])


def curve_table(b: dict, u: Units) -> Table:
    res = b["results"]
    size_col = Col(f"Size ({u.name})", "size", 11)
    if res is None:
        return Table(
            "Grading curve", [size_col, Col("Measured passing", "pct", 12)], [], ["No analysed photos yet."]
        )
    c = res["curve"]
    cols, series = [size_col, Col("Measured passing", "pct", 12)], [c["passing"]]
    band = res.get("band")
    if band:
        level = round(100 * band["level"])
        cols += [Col(f"{level}% range: low", "pct", 12), Col(f"{level}% range: high", "pct", 12)]
        series += [band["lower"], band["upper"]]
    for key in _primary_first(res):
        f = res["fits"][key]
        if f["success"] and f.get("curve"):
            cols.append(Col(model_name(key) + (" (primary)" if key == res["primary"] else ""), "pct", 15))
            series.append(f["curve"])
    lo, hi = curve_domain(b, u)
    rows = []
    for i, s in enumerate(c["sizes"]):
        vals = [ser[i] if i < len(ser) else None for ser in series]
        if lo * 0.999 <= u.size(s) <= hi * 1.001 and any(v is not None for v in vals):
            rows.append([u.size(s), *vals])
    notes = [
        f"Measured from {u.text(c['x_min'])} to {u.text(c['x_max'])}; outside that range only the models give "
        "values. Model columns are curves fitted to the measured one."
    ]
    return Table("Grading curve", cols, rows, notes)


def sieve_tables(b: dict, u: Units) -> list[Table]:
    return [
        Table(
            r["label"],
            [Col(f"Size ({u.name})", "size", 11), Col("Passing", "pct", 12)],
            [[u.size(s), f] for s, f in zip(r["sizes"], r["passing"], strict=False)],
            [f"Sieving imported from {r['source']}."],
        )
        for r in b["reference"]
    ]


def photos_table(b: dict, u: Units) -> Table:
    off = b.get("tz_offset_min", 0)
    cols = [
        Col("#", "int", 5),
        Col("Photo", "text", 22),
        Col("Taken", "time", 16),
        Col("Weight", "num", 9),
        Col("Fragments", "int", 10),
        Col("Area analysed (m²)", "num", 12),
        Col(f"Pixel size, near ({u.name})", "size", 13),
        Col(f"Pixel size, far ({u.name})", "size", 13),
        Col(f"Measured from ({u.name})", "size", 13),
        Col(f"Measured to ({u.name})", "size", 12),
        Col(f"P50 ({u.name})", "size", 10),
        Col(f"P80 ({u.name})", "size", 10),
        Col(f"Mean size ({u.name})", "size", 10),
        Col("Fines", "pct", 10),
        Col("Engine", "text", 12),
        Col("Revision", "int", 9),
        Col("Warnings", "text", 50),
    ]
    rows = [
        [
            p["index"] + 1,
            p["filename"],
            local_time(p.get("taken_at"), off),
            p.get("weight"),
            p["n_fragments"],
            p.get("area_m2"),
            u.size(p.get("pixel_near_m")),
            u.size(p.get("pixel_far_m")),
            u.size(p.get("x_min")),
            u.size(p.get("x_max")),
            u.size(p.get("p50")),
            u.size(p.get("p80")),
            u.size(p.get("mean")),
            p.get("fines"),
            p["engine"],
            p["revision"],
            "; ".join(p.get("warnings") or []),
        ]
        for p in b["photos"]
    ]
    notes = ["Pixel size: the ground size of one pixel at the nearest and farthest measured fragments."]
    return Table("Photos", cols, rows, notes)


def fragments_table(b: dict, u: Units) -> Table:
    metric = b["settings"]["psd"]["size_metric"]
    n = u.name
    cols = [
        Col("Photo", "text", 20),
        Col("Fragment", "int", 9),
        Col(f"Size ({n})", "size", 10),
        Col(f"Minor axis ({n})", "size", 11),
        Col(f"Major axis ({n})", "size", 11),
        Col(f"Equivalent circle diameter ({n})", "size", 14),
        Col(f"Feret min ({n})", "size", 10),
        Col(f"Feret max ({n})", "size", 10),
        Col(f"Minor axis, completed ({n})", "size", 13),
        Col("Area (m²)", "num3", 10),
        Col("Solidity", "num3", 9),
        Col("Orientation (°)", "num", 11),
        Col("Touches edge", "bool", 10),
        Col("Sampling weight", "num3", 11),
        Col("x (px)", "num", 9),
        Col("y (px)", "num", 9),
        Col("Scale (px/m)", "num", 10),
    ]
    rows = []
    for fs in b.get("fragments", []):
        for r in fs["rows"]:
            rows.append(
                [
                    fs["filename"],
                    r["id"],
                    u.size(r["size_m"]),
                    u.size(r["minor_m"]),
                    u.size(r["major_m"]),
                    u.size(r["ecd_m"]),
                    u.size(r["feret_min_m"]),
                    u.size(r["feret_max_m"]),
                    u.size(r["minor_c_m"]),
                    r["area_m2"],
                    r["solidity"],
                    r["orientation_deg"],
                    r["touches_edge"],
                    r["ht_weight"],
                    r["cx"],
                    r["cy"],
                    r["k_eff"],
                ]
            )
    notes = [
        f"Size is the {SIZE_METRICS.get(metric, metric)}, the size the curve uses.",
        "Sampling weight: how much a fragment counts in the curve, which corrects for fragments cut by the "
        "edge of the area and for the coarser resolution far away (Horvitz-Thompson). 0 = not counted.",
        "Minor axis, completed: estimated full size of fragments cut by the edge. Positions are in pixels of "
        "the working image.",
    ]
    return Table("Fragments", cols, rows, notes)


def record_summary(kind: str, payload: dict) -> str:
    """One line on an imported record, as the web app shows it."""
    n = lambda v: f"{v:.4g}" if isinstance(v, (int, float)) else str(v)  # noqa: E731
    if kind == "payload" and isinstance(payload.get("tonnes"), (int, float)):
        return f"{n(payload['tonnes'])} t"
    if kind == "sieve" and isinstance(payload.get("sizes_mm"), list) and payload["sizes_mm"]:
        s = payload["sizes_mm"]
        return f"{len(s)} sieve sizes, {n(s[0])} to {n(s[-1])} mm"
    if kind == "photo":
        parts = [
            " ".join(str(v) for v in (payload.get("make"), payload.get("model")) if v),
            f"{n(payload['focal_length_mm'])} mm lens"
            if isinstance(payload.get("focal_length_mm"), (int, float))
            else "",
            "GPS position" if isinstance(payload.get("gps_lat"), (int, float)) else "",
        ]
        return ", ".join(p for p in parts if p) or "Photo information"
    keys = list(payload)
    return ", ".join(keys[:4]) + (", ..." if len(keys) > 4 else "") if keys else "No values"


def records_table(b: dict, u: Units) -> Table:
    off = b.get("tz_offset_min", 0)
    cols = [
        Col("Data", "text", 16),
        Col("Source", "text", 10),
        Col("For", "text", 18),
        Col("Recorded", "time", 16),
        Col("Content", "text", 30),
        Col("Values (JSON)", "text", 60),
    ]
    rows = [
        [
            r.get("kind_label") or r["kind"],
            r["source"],
            r.get("image") or "The project",
            local_time(r.get("recorded_at"), off),
            record_summary(r["kind"], r.get("payload") or {}),
            json.dumps(r.get("payload") or {}, ensure_ascii=False, sort_keys=True),
        ]
        for r in b["records"]
    ]
    return Table("Imported data", cols, rows, [] if rows else ["Nothing imported for this project."])


def settings_table(b: dict) -> Table:
    rows = [[k, v] for k, v in _flatten(b["settings"])]
    return Table(
        "Settings",
        [Col("Setting", "text", 36), Col("Value", "text", 70)],
        rows,
        [
            "The settings in effect for this project when it was exported (site settings with the project's changes)."
        ],
    )


def _flatten(d: dict, prefix: str = "") -> list[tuple[str, str]]:
    out = []
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and v:
            out += _flatten(v, key + ".")
        else:
            out.append((key, v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)))
    return out


CSV_TABLES: dict[str, Callable] = {
    "curve": curve_table,
    "photos": photos_table,
    "fragments": fragments_table,
    "records": records_table,
}


def _cell(v, kind: str) -> str:
    if v is None:
        return ""
    if kind == "pct":
        return f"{100 * v:.3f}".rstrip("0").rstrip(".")
    if kind == "bool":
        return "yes" if v else "no"
    if kind == "time" and isinstance(v, datetime):
        return v.strftime("%Y-%m-%d %H:%M")
    if isinstance(v, float):
        return f"{v:.6g}"
    text = str(v)
    # a text cell that a spreadsheet would run as a formula (CSV injection) is kept as text
    return "'" + text if kind == "text" and text[:1] in ("=", "+", "-", "@", "\t", "\r") else text


def table_csv(t: Table) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow([c.header + (" (%)" if c.kind == "pct" else "") for c in t.cols])
    for row in t.rows:
        w.writerow([_cell(v, c.kind) for v, c in zip(row, t.cols, strict=True)])
    return buf.getvalue()


def project_csv(b: dict, table: str) -> str:
    """One table of the project export as CSV text."""
    return "\ufeff" + table_csv(CSV_TABLES[table](b, units_of(b)))


XLSX_FONT = "Arial"


class _Formats:
    def __init__(self, wb: xlsxwriter.Workbook, u: Units) -> None:
        base = {"font_name": XLSX_FONT, "font_size": 10, "valign": "top"}
        add = lambda **kw: wb.add_format({**base, **kw})  # noqa: E731
        self.title = add(bold=True, font_size=14)
        self.muted = add(font_color=INK_2)
        self.h2 = add(bold=True, font_size=11)
        self.head = add(bold=True, bg_color=SUNKEN, bottom=1, text_wrap=True, valign="bottom")
        self.label = add(bold=True)
        self.note = add(italic=True, font_color=INK_2)
        self.cell = {
            "text": add(),
            "wrap": add(text_wrap=True),
            "int": add(num_format="#,##0"),
            "num": add(num_format="0.00"),
            "num3": add(num_format="0.000"),
            "size": add(num_format=u.xlsx_format),
            "pct": add(num_format="0.0%"),
            "time": add(num_format="yyyy-mm-dd hh:mm", align="left"),
            "bool": add(align="center"),
        }


def _write(ws, r: int, c: int, v, kind: str, F: _Formats, wrap: bool = False) -> None:
    fmt = F.cell["wrap" if wrap and kind == "text" else kind]
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        ws.write_blank(r, c, None, fmt)
    elif kind == "time" and isinstance(v, datetime):
        ws.write_datetime(r, c, v, fmt)
    elif kind == "bool":
        ws.write_string(r, c, "yes" if v else "no", fmt)
    elif isinstance(v, (int, float)) and not isinstance(v, bool):
        ws.write_number(r, c, v, fmt)
    else:
        ws.write_string(r, c, str(v), fmt)  # always a string: text from imports never becomes a formula


def _table(ws, F: _Formats, t: Table, row: int, *, title: bool = True, wrap: bool = False) -> int:
    """Write a table at ``row``; returns the first free row after its notes."""
    if title:
        ws.write_string(row, 0, t.name, F.h2)
        row += 1
    for j, c in enumerate(t.cols):
        ws.write_string(row, j, c.header, F.head)
    for i, values in enumerate(t.rows, start=row + 1):
        for j, (v, c) in enumerate(zip(values, t.cols, strict=True)):
            _write(ws, i, j, v, c.kind, F, wrap)
    row += 1 + len(t.rows)
    for n in t.notes:
        ws.write_string(row, 0, n, F.note)
        row += 1
    return row + 1


def _items(ws, F: _Formats, title: str, items: list[Item], row: int) -> int:
    ws.write_string(row, 0, title, F.h2)
    row += 1
    for it in items:
        ws.write_string(row, 0, it.label, F.label)
        _write(ws, row, 1, it.value, it.kind, F)
        if it.note:
            ws.write_string(row, 2, it.note, F.note)
        row += 1
    return row + 1


def _data_sheet(wb, F: _Formats, t: Table) -> None:
    ws = wb.add_worksheet(t.name)
    for j, c in enumerate(t.cols):
        ws.set_column(j, j, c.width)
    ws.set_row(0, 30)
    ws.freeze_panes(1, 0)
    if t.rows:
        ws.autofilter(0, 0, len(t.rows), len(t.cols) - 1)
    _table(ws, F, t, 0, title=False)


def _summary_sheet(wb, F: _Formats, b: dict, u: Units) -> None:
    ws = wb.add_worksheet("Summary")
    for j, w in enumerate((34, 16, 40, 12, 14, 12, 10, 40)):
        ws.set_column(j, j, w)
    off = b.get("tz_offset_min", 0)
    ws.write_string(0, 0, f"Fragmentation of project {b['project']['name']}", F.title)
    ws.write_string(
        1, 0, f"Exported from Granulo {b['granulo_version']} on {time_text(b['generated_at'], off)}.", F.muted
    )
    row = _items(ws, F, "Project and method", project_items(b, u), 3)
    if b["results"] is None:
        ws.write_string(row, 0, "No analysed photos yet: there are no results to report.", F.note)
        row += 2
    else:
        row = _table(ws, F, sizes_table(b, u), row)
        row = _items(ws, F, "Fines and coverage", indicator_items(b, u), row)
        row = _table(ws, F, fits_table(b, u), row, wrap=True)
    warnings = b["warnings"] + ((b["results"] or {}).get("warnings") or [])
    if warnings:
        ws.write_string(row, 0, "Warnings", F.h2)
        for i, w in enumerate(warnings, start=row + 1):
            ws.write_string(i, 0, w, F.cell["text"])
        row += len(warnings) + 2
    row = _items(ws, F, "Provenance", audit_items(b), row)
    ws.write_string(
        row,
        0,
        "Sizes come from photos and are estimates: fines and rock hidden below the surface are not seen. "
        "The method is described in docs/methods.md.",
        F.note,
    )
    ws.activate()


def _log_axis_range(lo: float, hi: float) -> tuple[float, float]:
    """Excel draws a log axis's lines at the minimum times powers of ten, so the minimum is a whole decade;
    the maximum is a 1-2-5 step, as in the web app, so a decade with no data is not drawn."""
    return 10 ** math.floor(math.log10(lo)), snap_up_125(hi)


def _curve_sheet(wb, F: _Formats, b: dict, u: Units) -> None:
    t = curve_table(b, u)
    ws = wb.add_worksheet("Grading curve")
    for j, c in enumerate(t.cols):
        ws.set_column(j, j, c.width)
    ws.set_row(0, 30)
    ws.freeze_panes(1, 1)
    n = len(t.rows)
    row = _table(ws, F, t, 0, title=False)
    sieves, sieve_sizes = [], []
    for st in sieve_tables(b, u):
        top = row
        row = _table(ws, F, st, row)
        sieves.append((st.name, top + 2, top + 1 + len(st.rows)))  # data rows (title, header first)
        sieve_sizes += [r[0] for r in st.rows]
    res = b["results"]
    if res is None or not n:
        return

    # like the web app: the measured range and the sieve sizes, widened a little
    name = "Grading curve"
    c = res["curve"]
    pts = [r[0] for r in t.rows if r[1] is not None] + sieve_sizes + [u.size(c["x_min"]), u.size(c["x_max"])]
    pts = [v for v in pts if v]
    lo, hi = _log_axis_range(min(pts) / 1.6, max(pts) * 1.4)

    chart = wb.add_chart({"type": "scatter", "subtype": "straight"})
    cats = [name, 1, 0, n, 0]

    def col_of(header: str) -> int | None:
        return next((j for j, col in enumerate(t.cols) if col.header == header), None)

    chart.add_series(
        {
            "name": "Measured",
            "categories": cats,
            "values": [name, 1, 1, n, 1],
            "line": {"color": INK, "width": 2.25},
            "marker": {"type": "none"},
        }
    )
    primary = col_of(model_name(res["primary"]) + " (primary)")
    if primary is not None:
        chart.add_series(
            {
                "name": f"{model_name(res['primary'])} (primary model)",
                "categories": cats,
                "values": [name, 1, primary, n, primary],
                "line": {"color": MODEL_COLORS.get(res["primary"], INK_2), "width": 1.75},
                "marker": {"type": "none"},
            }
        )
    for label, first, last in sieves:
        chart.add_series(
            {
                "name": label,
                "categories": [name, first, 0, last, 0],
                "values": [name, first, 1, last, 1],
                "line": {"none": True},
                "marker": {
                    "type": "square",
                    "size": 7,
                    "border": {"color": INK, "width": 1.25},
                    "fill": {"color": "#FFFFFF"},
                },
            }
        )
    font = {"name": XLSX_FONT, "size": 9, "color": INK_2}
    chart.set_title(
        {
            "name": f"Grading curve: {b['project']['name']}",
            "name_font": {"name": XLSX_FONT, "size": 12, "bold": True, "color": INK},
        }
    )
    chart.set_x_axis(
        {
            "name": f"Size ({u.name}), log scale",
            "name_font": {**font, "bold": False},
            "num_font": font,
            "log_base": 10,
            "min": lo,
            "max": hi,
            "num_format": "#,##0" if u.name == "mm" else "General",
            "line": {"color": INK_3},
            "major_gridlines": {"visible": True, "line": {"color": GRID_MAJOR, "width": 0.75}},
            "minor_gridlines": {"visible": True, "line": {"color": GRID_MINOR, "width": 0.5}},
        }
    )
    chart.set_y_axis(
        {
            "name": "Passing",
            "name_font": {**font, "bold": False},
            "num_font": font,
            "min": 0,
            "max": 1,
            "major_unit": 0.1,
            "num_format": "0%",
            "line": {"color": INK_3},
            "major_gridlines": {"visible": True, "line": {"color": GRID_MINOR, "width": 0.75}},
        }
    )
    chart.set_legend({"position": "top", "font": font})
    chart.show_blanks_as("gap")
    chart.set_size({"width": 780, "height": 480})
    ws.insert_chart(1, len(t.cols) + 1, chart, {"x_offset": 12})


def workbook_bytes(b: dict) -> bytes:
    """The project export as an .xlsx file."""
    u = units_of(b)
    buf = io.BytesIO()
    wb = xlsxwriter.Workbook(
        buf, {"in_memory": True, "default_format_properties": {"font_name": XLSX_FONT, "font_size": 10}}
    )
    wb.set_properties(
        {
            "title": f"Fragmentation of project {b['project']['name']}",
            "subject": "Rock fragmentation: particle-size distribution from photos",
            "author": "Granulo",
            "comments": f"Exported by Granulo {b['granulo_version']}",
        }
    )
    F = _Formats(wb, u)
    _summary_sheet(wb, F, b, u)
    _curve_sheet(wb, F, b, u)
    for t in (photos_table(b, u), fragments_table(b, u), records_table(b, u), settings_table(b)):
        _data_sheet(wb, F, t)
    wb.close()
    return _square_corners(buf.getvalue())


def _square_corners(data: bytes) -> bytes:
    """Excel rounds a chart's frame unless told otherwise, and xlsxwriter does not say."""
    src = zipfile.ZipFile(io.BytesIO(data))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as dst:
        for info in src.infolist():
            body = src.read(info)
            if re.fullmatch(r"xl/charts/chart\d+\.xml", info.filename):
                text = body.decode("utf-8")
                if "<c:roundedCorners" not in text:
                    text = re.sub(r"(<c:lang [^>]*/>)", r'\1<c:roundedCorners val="0"/>', text, count=1)
                body = text.encode("utf-8")
            dst.writestr(info, body)
    return out.getvalue()


FORMAT = "granulo-project-export"
FORMAT_VERSION = 1


def build_bundle(
    session: Session, storage: Storage, project: Project, *, tz_offset_min: int = 0, fragments: bool = True
) -> dict[str, Any]:
    """Results of a project with its photos, fragments, imported data, settings and provenance."""
    res = project_results(session, storage, project)  # also refreshes the project's stored summary
    site = session.get(Site, project.site_id) if project.site_id else None
    metric = res["settings"]["psd"]["size_metric"]
    photos, frag_sets = [], []
    for p in res["photos"]:
        im = session.get(Image, p["image_id"])
        a = session.get(Analysis, p["analysis_id"])
        try:
            table, w = storage.load_fragments(a.id)
        except FileNotFoundError:
            table, w = None, None
        k = table.k_eff if table is not None and len(table) else np.zeros(0)
        photos.append(
            {
                **p,
                "taken_at": im.taken_at,
                "width": im.width,
                "height": im.height,
                "sha256": im.sha256,
                "engine": a.engine,
                "revision": a.revision,
                "model_sha": a.model_sha,
                "settings_hash": a.settings_hash,
                "code_version": a.code_version,
                "finished_at": a.finished_at,
                "area_m2": a.areas.get("roi_m2"),
                "pixel_near_m": float(1 / k.max()) if k.size else None,  # size of one pixel, near and far
                "pixel_far_m": float(1 / k.min()) if k.size else None,
                "scale_refs": len(a.scale.get("refs", [])),
                "scale_error": a.scale.get("loo_rel"),
                "warnings": list(a.warnings or []),
            }
        )
        if fragments and table is not None:
            sizes = table.size(metric)
            rows = []
            for row, size, weight in zip(table.to_rows(), sizes, w, strict=True):
                rows.append({"size_m": float(size), **row, "ht_weight": float(weight)})
            frag_sets.append(
                {
                    "photo": p["index"],
                    "image_id": im.id,
                    "analysis_id": a.id,
                    "filename": im.filename,
                    "rows": rows,
                }
            )
    out = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "generated_at": utcnow(),
        "granulo_version": __version__,
        "tz_offset_min": tz_offset_min,
        "project": {
            "id": project.id,
            "name": project.name,
            "site": None if site is None else {"id": site.id, "name": site.name},
            "dated_at": project.dated_at,
            "location": project.location,
            "notes": project.notes,
        },
        "settings": res["settings"],
        "settings_hash": canonical_hash(res["settings"]),
        "results": res["results"],
        "photos": photos,
        "skipped": res["skipped"],
        "warnings": res["warnings"],
        "reference": res["reference"],
        "records": list_records(session, project.id),
    }
    if fragments:
        out["fragments"] = frag_sets
    return jsonable(_iso_times(out))


def _iso_times(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _iso_times(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_iso_times(v) for v in obj]
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    return obj
