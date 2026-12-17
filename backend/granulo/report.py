"""The printable HTML report."""

from __future__ import annotations

import base64
from datetime import datetime
from typing import Any

import cv2
import numpy as np
from jinja2 import Environment, PackageLoader, StrictUndefined, select_autoescape
from markupsafe import Markup

from .export import (
    INK,
    MODEL_COLORS,
    QUANTILES,
    ChartData,
    Line,
    Points,
    ReadOff,
    Table,
    Threshold,
    Units,
    audit_items,
    fits_table,
    grading_svg,
    model_name,
    num,
    pct,
    photos_table,
    project_items,
    sizes_table,
    time_text,
    units_of,
)
from .imaging import composite
from .storage import Storage

_env = Environment(
    loader=PackageLoader("granulo", "templates"),
    autoescape=select_autoescape(["html", "j2"]),
    undefined=StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
)


def cell(v: Any, kind: str, unit: str = "mm") -> str:
    """A table cell as text (sizes are already in display units)."""
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    if kind == "size":
        return f"{v:,.1f}" if abs(v) < (100 if unit == "in" else 10) else f"{v:,.0f}"
    if kind == "pct":
        return pct(v)
    if kind == "num":
        return f"{v:,.0f}" if float(v).is_integer() else num(v, 2)
    if kind == "num3":
        return num(v, 3)
    if kind == "int":
        return f"{v:,}"
    if kind == "bool":
        return "yes" if v else ""
    if kind == "time" and isinstance(v, datetime):
        return f"{v.day} {v:%b %Y}, {v:%H:%M}"
    return str(v)


def table_view(t: Table, unit: str, keep: list[int] | None = None, notes: list[str] | None = None) -> dict:
    """A table as text for the template; ``keep`` picks columns (by position)."""
    numeric = {"size", "pct", "num", "num3", "int"}
    idx = keep if keep is not None else list(range(len(t.cols)))
    return {
        "name": t.name,
        "cols": [{"header": t.cols[j].header, "right": t.cols[j].kind in numeric} for j in idx],
        "rows": [[cell(r[j], t.cols[j].kind, unit) for j in idx] for r in t.rows],
        "notes": t.notes if notes is None else notes,
    }


def chart_view(b: dict, u: Units) -> tuple[str, list[dict]]:
    """The grading chart (SVG) and its legend, with the series the web app shows by default."""
    res = b["results"]
    c = res["curve"]
    d = ChartData(
        sizes=[s * u.factor for s in c["sizes"]],
        measured=c["passing"],
        unit=u.name,
        x_min=u.size(c["x_min"]),
        x_max=u.size(c["x_max"]),
    )
    legend = [{"label": "Measured", "kind": "line", "color": INK, "dash": ""}]
    band = res.get("band")
    if band:
        d.band = (band["lower"], band["upper"])
        legend.append({"label": f"{round(100 * band['level'])}% range over photos", "kind": "band"})
    fit = res["fits"].get(res["primary"])
    if fit and fit["success"] and fit.get("curve"):
        color = MODEL_COLORS.get(res["primary"], INK)
        d.lines.append(Line(model_name(res["primary"]), color, fit["curve"], model=True))
        legend.append(
            {
                "label": f"{model_name(res['primary'])} (primary model)",
                "kind": "line",
                "color": color,
                "dash": "",
            }
        )
    for r in b["reference"]:
        d.points.append(Points(r["label"], [s * u.factor for s in r["sizes"]], r["passing"]))
        legend.append({"label": r["label"], "kind": "points"})
    for k, p in (("P50", 0.5), ("P80", 0.8)):
        v = res["sizes"][k]["value"]
        if v is not None:
            d.readoffs.append(ReadOff(k, u.size(v), p))
    rep = b["settings"]["report"]
    d.thresholds = [Threshold("Fines", u.size(rep["fines_m"]))]
    svg = grading_svg(d, title=f"Grading curve of {b['project']['name']}")
    return svg, legend


def photo_thumbnail(storage: Storage, sha: str, analysis_id: int, width: int = 760) -> str | None:
    """The photo with its fragment outlines, as a JPEG data URI."""
    prev = storage.preview(sha)
    if not prev.exists():
        return None
    bgr = cv2.imdecode(np.fromfile(prev, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    ov = storage.analysis_file(analysis_id, "overlay.png")
    if ov.exists():
        bgra = cv2.imdecode(np.fromfile(ov, np.uint8), cv2.IMREAD_UNCHANGED)
        if bgra is not None and bgra.ndim == 3 and bgra.shape[2] == 4:
            rgba = cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGBA)
            if rgba.shape[:2] != rgb.shape[:2]:
                rgba = cv2.resize(rgba, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
            rgb = composite(rgb, rgba)
    if rgb.shape[1] > width:
        h = round(rgb.shape[0] * width / rgb.shape[1])
        rgb = cv2.resize(rgb, (width, h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else None


def report_context(b: dict, thumbnails: dict[int, str] | None = None) -> dict:
    u = units_of(b)
    off = b.get("tz_offset_min", 0)
    res = b["results"]
    bl = b["project"]
    ctx: dict[str, Any] = {
        "title": f"Fragmentation report: {bl['name']}",
        "project": bl["name"],
        "site": (bl.get("site") or {}).get("name") or "",
        "date": time_text(bl.get("dated_at"), off) if bl.get("dated_at") else "",
        "location": bl.get("location") or "",
        "generated": time_text(b["generated_at"], off),
        "version": b["granulo_version"],
        "unit": u.name,
        "n_photos": len(b["photos"]),
        "has_results": res is not None,
        "method": [
            it for it in project_items(b, u) if it.label not in ("Project", "Site", "Date", "Location")
        ],
        "audit": [{"label": it.label, "value": cell(it.value, it.kind, u.name)} for it in audit_items(b)],
        "warnings": b["warnings"] + ((res or {}).get("warnings") or []),
        "skipped": b["skipped"],
    }
    ctx["method"] = [{"label": it.label, "value": cell(it.value, it.kind, u.name)} for it in ctx["method"]]
    if res is None:
        return ctx
    stats = []
    for k in (*QUANTILES, "Mean size"):
        v = res["mean"] if k == "Mean size" else res["sizes"][k]
        stats.append(
            {
                "label": k,
                "value": cell(u.size(v["value"]), "size", u.name),
                "unit": u.name,
                "model": v["source"] == "model",
            }
        )
    stats.append(
        {
            "label": f"Fines, under {u.text(b['settings']['report']['fines_m'])}",
            "value": pct(res["fines"]["value"]),
            "unit": "",
            "model": res["fines"]["source"] == "model",
        }
    )
    svg, legend = chart_view(b, u)
    photos = []
    for p in b["photos"]:
        photos.append(
            {
                "n": p["index"] + 1,
                "filename": p["filename"],
                "image": (thumbnails or {}).get(p["analysis_id"]),
                "caption": f"P50 {u.text(p['p50'])}, P80 {u.text(p['p80'])}, {p['n_fragments']} fragments",
            }
        )
    ctx.update(
        {
            "stats": stats,
            "primary": model_name(res["primary"]),
            "chart": Markup(svg),
            "legend": legend,
            "sizes": table_view(sizes_table(b, u), u.name),
            "fits": table_view(fits_table(b, u), u.name),
            # the page is narrow: leave out pixel sizes, the measured range, revision and warnings (listed below)
            "photo_table": table_view(
                photos_table(b, u),
                u.name,
                keep=[0, 1, 2, 3, 4, 5, 10, 11, 12, 13, 14],
                notes=[f"Photo {p['index'] + 1}: {w}" for p in b["photos"] for w in p.get("warnings") or []],
            ),
            "photos": photos,
            "measured_range": f"{u.text(res['curve']['x_min'])} to {u.text(res['curve']['x_max'])}",
        }
    )
    return ctx


def render_report(b: dict, thumbnails: dict[int, str] | None = None) -> str:
    return _env.get_template("report.html.j2").render(**report_context(b, thumbnails))


def report_thumbnails(storage: Storage, b: dict) -> dict[int, str]:
    out = {}
    for p in b["photos"]:
        uri = photo_thumbnail(storage, p["sha256"], p["analysis_id"])
        if uri:
            out[p["analysis_id"]] = uri
    return out
