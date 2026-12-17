"""Operations shared by the API, the worker and the command line."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sqlmodel import Session, col, func, select

from . import __version__
from .db import Analysis, Image, Job, Project, ScaleRefRow, Site, utcnow
from .distributions import get_model
from .imaging import RoiSpec, encode_png, load_image, render_overlay_rgba, suggest_exclusions
from .pipeline import EditError, PipelineError, Prepared, apply_edits, measure, prepare, size_values
from .psd import PhotoPSD, Results, compute_results
from .scale import ScaleField, ScaleRef, detect_aruco, detect_spheres, edge_refs, fit_scale_field, sphere_ref
from .segment import get_engine
from .sensors import sieve_references
from .settings import ScaleSettings, Settings, canonical_hash, effective_settings
from .storage import Storage, atomic_write

TERMINAL = ("done", "failed", "cancelled")
BAKED_KEYS = ("size_metric", "w_max")  # PSD settings fixed at measurement time
DEFAULT = "default"  # source of the default scale's references and of the default area
ROI_KEYS = ("include", "exclude")  # what of the area changes the analysis (not its labels or source)


class ServiceError(ValueError):
    """A request that cannot be carried out as asked; the message is shown to the user."""

    def __init__(self, message: str, status_code: int = 409) -> None:
        super().__init__(message)
        self.status_code = status_code


def jsonable(obj: Any) -> Any:
    """Plain JSON values: numpy -> Python, NaN/inf -> None, tuples -> lists."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    return obj


# --- settings & scale ------------------------------------------------------------
def settings_for(session: Session, project: Project, overrides: dict | None = None) -> Settings:
    """Built-in -> site file -> site -> project -> ``overrides``."""
    site = session.get(Site, project.site_id) if project.site_id else None
    return effective_settings(site.settings if site else None, project.settings, overrides)


def ref_from_row(r: ScaleRefRow) -> ScaleRef:
    return ScaleRef(
        kind=r.kind, x=r.x, y=r.y, k=r.k, sigma_rel=r.sigma_rel, weight=r.weight, meta=dict(r.meta or {})
    )


def image_refs(session: Session, image_id: int) -> list[ScaleRef]:
    rows = session.exec(
        select(ScaleRefRow).where(ScaleRefRow.image_id == image_id).order_by(ScaleRefRow.id)
    ).all()
    return [ref_from_row(r) for r in rows]


def ref_row(image_id: int, ref: ScaleRef, source: str) -> ScaleRefRow:
    """A reference to store; ``source``: auto | manual | default."""
    return ScaleRefRow(
        image_id=image_id,
        kind=ref.kind,
        x=ref.x,
        y=ref.y,
        k=ref.k,
        sigma_rel=ref.sigma_rel,
        weight=ref.weight,
        meta=jsonable(ref.meta),
        source=source,
    )


def default_scale_refs(width: int, height: int, sc: ScaleSettings) -> list[ScaleRef]:
    """The default scale for a photo of this size, from the settings' scene widths."""
    return edge_refs(width, height, sc.default_top_width_m, sc.default_bottom_width_m, DEFAULT)


def roi_for_analysis(roi: dict | None) -> dict:
    """The part of a stored area that the analysis uses: its polygons ({} = the whole photo)."""
    out = {k: list((roi or {}).get(k) or []) for k in ROI_KEYS}
    return out if any(out.values()) else {}


def scale_field_for(refs: list[ScaleRef], image: Image, model: str = "auto") -> ScaleField:
    return fit_scale_field(refs, model=model, image_shape=(image.height, image.width))


def segmentation_key(image_sha: str, refs: list[ScaleRef], roi: dict, st: Settings, model: str = "") -> str:
    """Everything that changes the label map: photo, scale, area, segmentation settings, model weights, code."""
    return canonical_hash(
        {
            "image": image_sha,
            "refs": [r.to_dict() for r in refs],
            "roi": roi or {},
            "segmentation": st.segmentation.model_dump(),
            "area": st.area.model_dump(),
            "scale_model": st.scale.model,
            "model": model,
            "code": __version__,
        }
    )


# --- queueing ------------------------------------------------------------------
def queue_analysis(
    session: Session,
    image: Image,
    overrides: dict | None = None,
    *,
    kind: str = "segment",
    parent: Analysis | None = None,
    edit: dict | None = None,
) -> tuple[Analysis, Job]:
    """Snapshot the inputs (scale references, area, settings) and queue a job for the worker."""
    project = session.get(Project, image.project_id)
    if project is None:  # pragma: no cover - foreign key
        raise ServiceError("The photo's project no longer exists.", 404)
    st = settings_for(session, project, overrides)
    refs = image_refs(session, image.id)
    if not refs and kind == "segment" and st.scale.use_default:  # Scale step skipped: the default scale
        session.add_all(
            ref_row(image.id, r, DEFAULT) for r in default_scale_refs(image.width, image.height, st.scale)
        )
        session.flush()
        refs = image_refs(session, image.id)
    if not refs:
        raise ServiceError(
            "Add a scale reference (the scale balls, a known length or a marker) before analysing."
        )
    try:
        scale_field_for(refs, image, st.scale.model)
    except ValueError as exc:
        raise ServiceError(f"The scale references cannot be used: {exc}") from exc
    model_key = ""
    if kind == "segment":
        try:
            engine = get_engine(st.segmentation.engine)
        except KeyError as exc:
            raise ServiceError(str(exc.args[0]), 422) from exc
        ok, why = engine.available()
        if not ok:
            raise ServiceError(f"Engine '{engine.label}' is not available: {why}")
        model_key = engine.cache_key(engine.params(st.segmentation.params))
    elif parent is None or parent.status != "done":
        raise ServiceError("Re-measuring needs a finished analysis to start from.")
    last = session.exec(select(func.max(Analysis.revision)).where(Analysis.image_id == image.id)).one()
    a = Analysis(
        image_id=image.id,
        revision=int(last or 0) + 1,
        parent_id=parent.id if parent else None,
        kind=kind,
        status="queued",
        engine=st.segmentation.engine if kind == "segment" else (parent.engine if parent else ""),
        inputs={
            "refs": [r.to_dict() for r in refs],
            "roi": roi_for_analysis(image.roi),
            "overrides": overrides or {},
        },
        settings=st.model_dump(mode="json"),
        settings_hash=st.full_hash(),
        seg_key=segmentation_key(image.sha256, refs, roi_for_analysis(image.roi), st, model_key)
        if kind == "segment"
        else "",
        model_sha=parent.model_sha if parent is not None and kind != "segment" else "",
        code_version=__version__,
        edit=edit or {},
    )
    session.add(a)
    session.flush()
    job = Job(kind=kind, analysis_id=a.id, image_id=image.id, message="Waiting for the worker")
    session.add(job)
    session.commit()
    session.refresh(a)
    session.refresh(job)
    return a, job


def measure_and_store(
    storage: Storage,
    analysis_id: int,
    labels: np.ndarray,
    prep: Prepared,
    st: Settings,
    *,
    timings: dict | None = None,
    meta: dict | None = None,
    t_run: float | None = None,
    phase: Callable[[float, float, str], None] | None = None,
) -> dict:
    """Measure a label map and save the analysis files (labels, fragments, overlay); return the analysis fields."""
    phase = phase or (lambda *_: None)
    phase(0.85, 0.96, "Measuring fragments")
    t0 = time.perf_counter()
    m = measure(labels, prep.roi, prep.k_map, st)
    timings = {**(timings or {}), "measure": round(time.perf_counter() - t0, 3)}

    phase(0.96, 1.0, "Saving")
    storage.save_labels(analysis_id, labels, prep.roi)
    storage.save_fragments(analysis_id, m.fragments, m.weights)
    vals = size_values(m, st)
    if vals:
        v = np.array(list(vals.values()))
        vrange = (float(np.percentile(v, 2)), float(np.percentile(v, 98)))
    else:
        vrange = None
    overlay = render_overlay_rgba(labels, roi=prep.roi, values=vals, value_range=vrange)
    atomic_write(storage.analysis_file(analysis_id, "overlay.png"), encode_png(overlay))
    if t_run is not None:
        # stage timings overlap (an engine's "total" contains its stages), so the run time is kept on its own
        timings["run"] = round(time.perf_counter() - t_run, 3)
    return jsonable(
        {
            "n_fragments": len(m.fragments),
            "timings": timings,
            "meta": {
                **(meta or {}),
                "working_scale": prep.s,
                "working_size": list(prep.roi.shape[::-1]),
                "overlay_log10_range": list(vrange) if vrange else None,
            },
            "warnings": prep.warnings,
            "quality": prep.quality.to_dict(),
            "scale": prep.field_orig.to_dict(),
            "psd": m.psd.to_dict(),
            "areas": {k: float(v) for k, v in vars(m.areas).items()},
        }
    )


def edit_analysis(session: Session, storage: Storage, parent: Analysis, ops: Sequence[dict]) -> Analysis:
    """Apply hand edits to a finished analysis; the result becomes a new revision and the photo's current one.

    Edits take about a second, so they run here instead of waiting behind detections in the worker queue.
    They keep the parent's scale, area and settings: only the outlines change.
    """
    if parent.status != "done":
        raise ServiceError("Only a finished detection can be edited.")
    image = session.get(Image, parent.image_id)
    if image is None:  # pragma: no cover - foreign key
        raise ServiceError("The photo no longer exists.", 404)
    if image.current_analysis_id != parent.id:
        # another tab (or person) changed the outlines in the meantime: editing the old ones would drop that work
        raise ServiceError(
            "The outlines of this photo changed since you opened it, for example in another tab. "
            "Reload the photo to see the latest ones, then make the change again.",
            409,
        )
    t_run = time.perf_counter()
    st = Settings.model_validate(parent.settings)
    refs = [ScaleRef.from_dict(r) for r in parent.inputs.get("refs", [])]
    img = load_image(storage.original(image.sha256, image.mime))
    try:
        prep = prepare(
            img.rgb, refs, RoiSpec.from_dict(parent.inputs.get("roi")), st, scale_model=st.scale.model
        )
    except PipelineError as exc:
        raise ServiceError(str(exc)) from exc
    labels, _ = storage.load_labels(parent.id)
    if labels.shape != prep.roi.shape:
        raise ServiceError("The working size of the photo changed since the detection: run a new detection.")
    try:
        labels = apply_edits(labels, prep.roi, ops, s=prep.s, min_px=st.segmentation.min_fragment_px)
    except EditError as exc:
        raise ServiceError(str(exc), 422) from exc

    last = session.exec(select(func.max(Analysis.revision)).where(Analysis.image_id == image.id)).one()
    a = Analysis(
        image_id=image.id,
        revision=int(last or 0) + 1,
        parent_id=parent.id,
        kind="edit",
        status="running",
        engine=parent.engine,
        inputs=dict(parent.inputs),
        settings=dict(parent.settings),
        settings_hash=parent.settings_hash,
        code_version=__version__,
        model_sha=parent.model_sha,
        edit={"ops": jsonable(list(ops))},
    )
    session.add(a)
    session.flush()
    aid = a.id
    try:
        out = measure_and_store(storage, aid, labels, prep, st, meta={"labels_from": parent.id}, t_run=t_run)
    except Exception:
        session.rollback()
        storage.remove_analysis(aid)
        raise
    for k, v in out.items():
        setattr(a, k, v)
    a.status, a.finished_at = "done", utcnow()
    image.current_analysis_id = aid
    session.add_all([a, image])
    session.commit()
    session.refresh(a)
    return a


def latest_job(session: Session, analysis_id: int) -> Job | None:
    return session.exec(select(Job).where(Job.analysis_id == analysis_id).order_by(Job.id.desc())).first()


def request_cancel(session: Session, job: Job) -> Job:
    """Queued jobs are cancelled at once; running ones stop at their next progress report."""
    if job.status in TERMINAL:
        return job
    now = utcnow()
    if job.status == "queued":
        job.status = "cancelled"
        job.message = "Cancelled"
        job.finished_at = now
        a = session.get(Analysis, job.analysis_id)
        if a is not None:
            a.status = "cancelled"
            a.finished_at = now
            session.add(a)
    else:
        job.cancel_requested = True
        job.message = "Cancelling..."
    job.updated_at = now
    session.add(job)
    session.commit()
    session.refresh(job)
    return job


# --- results ---------------------------------------------------------------------
def _baked_settings(st: Settings, psd: PhotoPSD) -> tuple[Settings, list[str]]:
    """Curve/fit settings from ``st`` but the measurement-time PSD settings of the photo."""
    warnings = []
    upd = {}
    if psd.size_metric != st.psd.size_metric:
        upd["size_metric"] = psd.size_metric
        warnings.append(
            f"This photo was measured by '{psd.size_metric}', not '{st.psd.size_metric}': re-measure it to apply."
        )
    if not upd:
        return st, warnings
    return st.model_copy(update={"psd": st.psd.model_copy(update=upd)}), warnings


def _fragment_inputs(
    storage: Storage, analyses: Sequence[Analysis], st: Settings
) -> tuple[np.ndarray, np.ndarray] | None:
    """(sizes, weights) of the measured fragments, for maximum-likelihood fits."""
    sizes, weights = [], []
    for a in analyses:
        try:
            table, w = storage.load_fragments(a.id)
        except FileNotFoundError:
            continue
        if not len(table):
            continue
        q = table.area_m2 if st.psd.weighting == "area" else table.volume_m3()
        sel = w > 0
        sizes.append(table.size(st.psd.size_metric)[sel])
        weights.append((w * q)[sel])
    return (np.concatenate(sizes), np.concatenate(weights)) if sizes else None


def results_dict(res: Results) -> dict:
    """``Results.to_dict()`` plus every fitted model sampled on the curve's size grid (for charts)."""
    d = res.to_dict()
    for key, fit in res.fits.items():
        y = None
        if fit.success:
            try:
                y = get_model(key).cdf(res.curve.sizes, fit.theta())
            except (ValueError, FloatingPointError, KeyError):
                y = None
        d["fits"][key]["curve"] = None if y is None else [float(v) if np.isfinite(v) else None for v in y]
    return jsonable(d)


def photo_results(
    session: Session, storage: Storage, analysis: Analysis, overrides: dict | None = None
) -> dict:
    image = session.get(Image, analysis.image_id)
    project = session.get(Project, image.project_id)
    psd = PhotoPSD.from_dict(analysis.psd)
    st, warnings = _baked_settings(settings_for(session, project, overrides), psd)
    res = compute_results([psd], st, fragments=_fragment_inputs(storage, [analysis], st), with_band=False)
    res.warnings = warnings + res.warnings
    return results_dict(res)


def summary_basis(session: Session, project: Project, st: Settings) -> str:
    """What a project's stored summary depends on: when this changes, the summary is out of date."""
    rows = session.exec(
        select(Image.id, Image.current_analysis_id, Image.include_in_project, Image.weight, Analysis.status)
        .join(Analysis, col(Analysis.id) == col(Image.current_analysis_id), isouter=True)
        .where(Image.project_id == project.id)
        .order_by(col(Image.id))
    ).all()
    return canonical_hash(
        {
            "settings": st.full_hash(),
            "images": [list(r) for r in rows],
            "code": __version__,
        }
    )


def _store_summary(session: Session, project: Project, summary: dict) -> None:
    project.summary = jsonable({**summary, "computed_at": utcnow().isoformat()})
    session.add(project)
    session.commit()


def project_results(
    session: Session, storage: Storage, project: Project, overrides: dict | None = None
) -> dict:
    """Merge the current analyses of all included photos of a project.

    Without ``overrides`` the project's summary (P50, P80, mean size, fines) is stored too, for the project list and trends.
    """
    st = settings_for(session, project, overrides)
    basis = summary_basis(session, project, st)
    images = session.exec(select(Image).where(Image.project_id == project.id).order_by(Image.id)).all()
    used: list[tuple[Image, Analysis]] = []
    skipped = []
    for im in images:
        if not im.include_in_project:
            skipped.append({"image_id": im.id, "filename": im.filename, "reason": "Left out of the project"})
            continue
        a = session.get(Analysis, im.current_analysis_id) if im.current_analysis_id else None
        if a is None or a.status != "done":
            skipped.append({"image_id": im.id, "filename": im.filename, "reason": "Not analysed yet"})
            continue
        used.append((im, a))
    out: dict[str, Any] = {
        "project_id": project.id,
        "results": None,
        "photos": [],
        "skipped": skipped,
        "warnings": [],
        "settings": st.model_dump(mode="json"),
        "reference": sieve_references(session, project.id),
    }
    if not used:
        out["warnings"].append("No analysed photos yet.")
        if not overrides:
            _store_summary(session, project, {"n_photos": 0, "basis": basis})
        return jsonable(out)

    psds = [PhotoPSD.from_dict(a.psd) for _, a in used]
    metrics = {p.size_metric for p in psds}
    if len(metrics) > 1:
        out["warnings"].append(
            "Photos were measured with different size definitions (" + ", ".join(sorted(metrics)) + "): "
            "re-measure them so they can be compared."
        )
    st, w0 = _baked_settings(st, psds[0])
    out["warnings"] += w0
    weights = None
    if st.merge.mode == "weighted":
        weights = [float(im.weight or 0.0) for im, _ in used]
        if not any(weights):
            raise ServiceError("Weighted merging needs a weight (for example tonnage) on at least one photo.")
    mle = _fragment_inputs(storage, [a for _, a in used], st)
    res: Results = compute_results(psds, st, fragments=mle, weights=weights, with_band=True)

    # each photo on its own: the same readings, with the primary model outside its measured range
    st_photo = st.model_copy(
        update={
            "fit": st.fit.model_copy(update={"models": [res.primary] if res.primary else []}),
            "merge": st.merge.model_copy(update={"mode": "pooled"}),
        }
    )
    for i, ((im, a), p) in enumerate(zip(used, psds, strict=True)):
        r = compute_results([p], st_photo, with_band=False)
        c = r.curve
        out["photos"].append(
            {
                "index": i,
                "image_id": im.id,
                "analysis_id": a.id,
                "filename": im.filename,
                "weight": im.weight,
                "n_fragments": a.n_fragments,
                "x_min": c.x_min,
                "x_max": c.x_max,
                "p50": r.sizes["P50"].value,
                "p80": r.sizes["P80"].value,
                "mean": r.mean.value,
                "fines": r.fines.value,
                "passing": [None if not np.isfinite(v) else float(v) for v in c.passing],
            }
        )
    for o in res.outliers:
        o["image_id"] = used[o["index"]][0].id
    out["results"] = results_dict(res)
    if not overrides:
        _store_summary(
            session,
            project,
            {
                "n_photos": len(used),
                "p50": res.sizes["P50"].value,
                "p80": res.sizes["P80"].value,
                "p50_source": res.sizes["P50"].source,
                "p80_source": res.sizes["P80"].source,
                "mean": res.mean.value,
                "fines": res.fines.value,
                "basis": basis,
            },
        )
    return jsonable(out)


def trends(session: Session, storage: Storage, site_id: int | None = None) -> dict:
    """P50, P80, mean size and fines of every project, by date.

    Stored summaries are used when still current; out-of-date ones are recomputed here.
    """
    stmt = select(Project)
    if site_id is not None:
        stmt = stmt.where(Project.site_id == site_id)
    rows = []
    for b in session.exec(stmt).all():
        problem = None
        if (b.summary or {}).get("basis") != summary_basis(session, b, settings_for(session, b)):
            try:
                project_results(session, storage, b)
            except ServiceError as exc:
                problem = str(exc)
        s = {} if problem else (b.summary or {})
        rows.append(
            {
                "project_id": b.id,
                "name": b.name,
                "location": b.location,
                "dated_at": b.dated_at,
                "created_at": b.created_at,
                "n_photos": int(s.get("n_photos") or 0),
                **{k: s.get(k) for k in ("p50", "p80", "p50_source", "p80_source", "mean", "fines")},
                "problem": problem,
            }
        )
    rows.sort(key=lambda r: (str(r["dated_at"] or r["created_at"]), r["project_id"]))
    return jsonable({"projects": rows})


MAX_OBJECTS = 8
# scale objects are not rock: the analysis area leaves them out, with a margin for their shadow and outline
OBJECT_LABELS = {"sphere": "Scale ball", "aruco": "Scale marker"}
OBJECT_MARGIN = 1.3


def _n(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def scale_objects(rgb: np.ndarray, sc: ScaleSettings) -> tuple[list[ScaleRef], str]:
    """Scale objects found automatically in a full-resolution photo, and what they are called."""
    if sc.kind not in ("sphere", "aruco"):  # a known length cannot be found automatically
        return [], ""
    if sc.kind == "sphere":
        cands = detect_spheres(rgb, sc.sphere_color, max_count=MAX_OBJECTS)
        refs = [
            sphere_ref(
                c.cx, c.cy, c.minor, sc.sphere_diameter_m, major_px=c.major, angle=c.angle, source="auto"
            )
            for c in cands
        ]
        return refs, f"{sc.sphere_color} ball"
    try:
        return detect_aruco(rgb, sc.aruco_marker_m, sc.aruco_dictionary)[:MAX_OBJECTS], "marker"
    except (RuntimeError, AttributeError):  # OpenCV without the ArUco module
        return [], "marker"


def drop_default_refs(session: Session, image_id: int) -> None:
    """Remove the default scale (when a real reference is added)."""
    rows = session.exec(
        select(ScaleRefRow).where(ScaleRefRow.image_id == image_id, ScaleRefRow.source == DEFAULT)
    ).all()
    for r in rows:
        session.delete(r)


def default_scale_text(sc: ScaleSettings) -> str:
    return (
        f"the default scale ({sc.default_top_width_m:.3g} m across the top of the photo, "
        f"{sc.default_bottom_width_m:.3g} m across the bottom)"
    )


def apply_scale_default(
    session: Session, storage: Storage, im: Image, st: Settings, *, replace: bool = False, find: bool = True
) -> str:
    """Give the photo a scale: the objects found in it, else the default scale. Returns what was done."""
    rows = session.exec(select(ScaleRefRow).where(ScaleRefRow.image_id == im.id)).all()
    if rows and not replace:
        return ""
    for r in rows:
        session.delete(r)
    refs, what = [], ""
    if find:
        refs, what = scale_objects(load_image(storage.original(im.sha256, im.mime)).rgb, st.scale)
    if refs:
        session.add_all(ref_row(im.id, r, "auto") for r in refs)
        return f"Scale: found {_n(len(refs), what)}."
    if not st.scale.use_default:
        return "Scale: no scale object found and the default scale is off, so set the scale by hand."
    session.add_all(ref_row(im.id, r, DEFAULT) for r in default_scale_refs(im.width, im.height, st.scale))
    none = f"no {what} found, so " if what else ""
    return f"Scale: {none}using {default_scale_text(st.scale)}."


def _clip(x: float, y: float, im: Image) -> list[float]:
    return [round(min(max(x, 0.0), im.width), 1), round(min(max(y, 0.0), im.height), 1)]


def object_polygon(row: ScaleRefRow, im: Image) -> list[list[float]] | None:
    """The outline of a scale object (ball or marker) with a margin, in photo pixels; None for other kinds."""
    m = row.meta or {}
    if row.kind == "sphere":
        a = OBJECT_MARGIN * float(m.get("major_px", m.get("minor_px", 0.0))) / 2
        b = OBJECT_MARGIN * float(m.get("minor_px", 0.0)) / 2
        if a <= 0 or b <= 0:
            return None
        t = math.radians(float(m.get("angle", 0.0)))
        pts = []
        for i in range(24):
            u = 2 * math.pi * i / 24
            ex, ey = a * math.cos(u), b * math.sin(u)
            pts.append(
                _clip(
                    row.x + ex * math.cos(t) - ey * math.sin(t),
                    row.y + ex * math.sin(t) + ey * math.cos(t),
                    im,
                )
            )
        return pts
    if row.kind == "aruco" and m.get("corners"):
        return [
            _clip(row.x + OBJECT_MARGIN * (x - row.x), row.y + OBJECT_MARGIN * (y - row.y), im)
            for x, y in m["corners"]
        ]
    return None


def object_exclusions(session: Session, im: Image) -> tuple[list[list[list[float]]], list[str]]:
    rows = session.exec(select(ScaleRefRow).where(ScaleRefRow.image_id == im.id)).all()
    polys, labels = [], []
    for r in rows:
        poly = object_polygon(r, im)
        if poly:
            polys.append(poly)
            labels.append(OBJECT_LABELS[r.kind])
    return polys, labels


def sync_object_exclusions(session: Session, im: Image) -> None:
    """Keep the scale objects left out of the photo's analysis area (when it has one); no commit."""
    if not im.roi:
        return
    roi = dict(im.roi)
    exclude = list(roi.get("exclude") or [])
    labels = list(roi.get("exclude_labels") or [])
    labels += [""] * (len(exclude) - len(labels))
    keep = [i for i, lab in enumerate(labels) if lab not in OBJECT_LABELS.values()]
    polys, obj_labels = object_exclusions(session, im)
    roi["exclude"] = [exclude[i] for i in keep] + polys
    roi["exclude_labels"] = [labels[i] for i in keep] + obj_labels
    im.roi = jsonable(roi)
    session.add(im)


def area_scale(session: Session, im: Image, st: Settings | None = None) -> ScaleField | None:
    """The photo's scale for finding open ground: its references, else the default scale (None if neither fits)."""
    refs = image_refs(session, im.id)
    if not refs and st is not None:
        refs = default_scale_refs(im.width, im.height, st.scale)
    try:
        return scale_field_for(refs, im) if refs else None
    except ValueError:
        return None


def default_area(session: Session, storage: Storage, im: Image, st: Settings | None = None) -> dict:
    """The whole photo, less what is found to leave out and the scale objects."""
    prev = load_image(storage.preview(im.sha256)).rgb
    found = suggest_exclusions(prev, prev.shape[1] / im.width, field=area_scale(session, im, st))
    polys, labels = object_exclusions(session, im)
    return jsonable(
        {
            "include": [],
            "exclude": [[list(p) for p in sg.polygon] for sg in found] + polys,
            "exclude_labels": [sg.label for sg in found] + labels,
            "source": DEFAULT,
        }
    )


def apply_area_default(
    session: Session, storage: Storage, im: Image, st: Settings | None = None, *, replace: bool = False
) -> str:
    """Set the default analysis area when the photo has none (or always, with ``replace``)."""
    if im.roi and not replace:
        return ""
    session.flush()  # the scale objects just found are part of the default area
    im.roi = default_area(session, storage, im, st)
    session.add(im)
    labels = sorted(set(im.roi["exclude_labels"]))
    if not labels:
        return "Area: the whole photo (nothing found to leave out)."
    n = len(im.roi["exclude"])
    return f"Area: the whole photo, leaving out {_n(n, 'area')} found automatically ({'; '.join(labels)})."


def busy_job(session: Session, image_id: int) -> Job | None:
    return session.exec(
        select(Job)
        .where(Job.image_id == image_id, col(Job.status).notin_(TERMINAL))
        .order_by(col(Job.id).desc())
    ).first()


def apply_detect_default(session: Session, im: Image) -> tuple[Job | None, str]:
    """Detect the fragments with the default engine, unless the photo has (or is getting) an analysis."""
    job = busy_job(session, im.id)
    if job is not None:
        return job, "Detection: already running."
    cur = session.get(Analysis, im.current_analysis_id) if im.current_analysis_id else None
    if cur is not None and cur.status == "done":
        return None, "Detection: already done."
    a, job = queue_analysis(session, im)
    return job, f"Detection: started with the default engine ({a.engine})."


@dataclass
class Applied:
    messages: list[str] = field(default_factory=list)
    job: Job | None = None


def apply_defaults(
    session: Session,
    storage: Storage,
    im: Image,
    st: Settings,
    *,
    scale: bool = True,
    area: bool = True,
    detect: bool = False,
    replace: bool = False,
) -> Applied:
    """Fill in the steps asked for with their defaults, then commit."""
    out = Applied()
    if scale:
        out.messages.append(apply_scale_default(session, storage, im, st, replace=replace))
        session.flush()
        sync_object_exclusions(session, im)
    if area:
        out.messages.append(apply_area_default(session, storage, im, st, replace=replace))
    session.commit()
    session.refresh(im)
    if detect:
        out.job, msg = apply_detect_default(session, im)
        out.messages.append(msg)
    out.messages = [m for m in out.messages if m]
    return out
