"""The web API (/api/v1) and the built UI."""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
import unicodedata
from collections.abc import AsyncIterable, AsyncIterator, Iterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import quote

import numpy as np
import tomli_w
from asyncer import asyncify
from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import ValidationError
from sqlalchemy.engine import Engine
from sqlmodel import Session, SQLModel, col, func, select
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from . import __version__
from . import settings as settings_mod
from .db import Analysis, Image, Job, Project, ScaleRefRow, SensorRecord, Site, init_db, utcnow
from .distributions import MODELS
from .export import build_bundle, project_csv, workbook_bytes
from .imaging import UnsupportedImage, encode_labels_png, load_image, suggest_exclusions
from .report import render_report, report_thumbnails
from .scale import (
    EllipseCandidate,
    ScaleRef,
    aruco_ref_from_corners,
    detect_aruco,
    detect_spheres,
    edge_refs,
    line_ref,
    snap_sphere,
    sphere_at,
    sphere_ref,
)
from .schemas import (
    AnalysisIn,
    AnalysisOut,
    AreaSuggestion,
    ArucoRefIn,
    BallSizeIn,
    DefaultsIn,
    DefaultsOut,
    DetectIn,
    DetectOut,
    DistributionModelOut,
    EditIn,
    EngineOut,
    FragmentRow,
    FragmentsOut,
    ImageOut,
    ImagePatch,
    ImportOut,
    JobOut,
    JobStatus,
    LineRefIn,
    ManualRefIn,
    ProjectIn,
    ProjectOut,
    ProjectPatch,
    ProjectResultsOut,
    QueueOut,
    ResultsOut,
    ScaleByHandIn,
    ScaleFieldOut,
    ScaleRefIn,
    ScaleRefOut,
    SensorAdapterOut,
    SensorRecordOut,
    SensorRecordsIn,
    SettingsOut,
    SphereRefIn,
    TrendsOut,
    UploadError,
    UploadOut,
    VersionOut,
)
from .segment import list_engines
from .sensors import (
    ParsedRecord,
    SensorDataError,
    adapter_for,
    adapters,
    import_records,
    list_records,
    records_from,
)
from .services import (
    DEFAULT,
    TERMINAL,
    ServiceError,
    apply_defaults,
    area_scale,
    drop_default_refs,
    edit_analysis,
    image_refs,
    jsonable,
    latest_job,
    photo_results,
    project_results,
    queue_analysis,
    ref_row,
    request_cancel,
    scale_field_for,
    settings_for,
    sync_object_exclusions,
    trends,
)
from .settings import (
    DATA_DIR,
    FRONTEND_DIST,
    Settings,
    deep_merge,
    effective_settings,
    ensure_dirs,
    site_defaults,
)
from .storage import Storage, atomic_write


def get_session(request: Request) -> Iterator[Session]:
    with Session(request.app.state.engine) as session:
        yield session


def get_storage(request: Request) -> Storage:
    return request.app.state.storage


SessionDep = Annotated[Session, Depends(get_session)]
StorageDep = Annotated[Storage, Depends(get_storage)]


def get_or_404[T: SQLModel](session: Session, model: type[T], obj_id: int, what: str) -> T:
    obj = session.get(model, obj_id)
    if obj is None:
        raise HTTPException(status_code=404, detail=f"{what} {obj_id} not found")
    return obj


meta_router = APIRouter(tags=["meta"])


@meta_router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@meta_router.get("/version")
def version(request: Request) -> VersionOut:
    url = request.app.state.engine.url
    return VersionOut(
        version=__version__, engines=[e["name"] for e in list_engines()], database=url.render_as_string()
    )


@meta_router.get("/engines")
def engines() -> list[EngineOut]:
    return [EngineOut(**e) for e in list_engines()]


@meta_router.get("/distribution-models")
def distribution_models() -> list[DistributionModelOut]:
    return [DistributionModelOut(**m.describe()) for m in MODELS.values()]


def _settings_out() -> SettingsOut:
    return SettingsOut(
        effective=effective_settings().model_dump(mode="json"),
        site_file=site_defaults(),
        json_schema=Settings.model_json_schema(),
    )


@meta_router.get("/settings")
def get_settings() -> SettingsOut:
    """Site-wide defaults: built-in values merged with ``config/defaults.toml``."""
    return _settings_out()


def _diff(base: dict, new: dict) -> dict:
    out: dict[str, Any] = {}
    for k, v in new.items():
        b = base.get(k)
        if isinstance(v, dict) and isinstance(b, dict):
            d = _diff(b, v)
            if d:
                out[k] = d
        elif v != b and v is not None:  # TOML has no null: "None" values fall back to built-in defaults
            out[k] = v
    return out


@meta_router.put("/settings")
def put_settings(overrides: dict[str, Any]) -> SettingsOut:
    """Replace the site-wide overrides. Only values that differ from the built-in defaults are stored."""
    builtin = Settings().model_dump(mode="json")
    st = Settings.model_validate(deep_merge(builtin, overrides))  # ValidationError -> 422
    diff = _diff(builtin, st.model_dump(mode="json"))
    path = settings_mod.DEFAULTS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".toml.tmp")
    tmp.write_text(
        "# Site-wide analysis defaults (edited from the Granulo settings page)\n" + tomli_w.dumps(diff)
    )
    tmp.replace(path)
    return _settings_out()


projects_router = APIRouter(prefix="/projects", tags=["projects"])


def project_out(session: Session, b: Project) -> ProjectOut:
    n_images = session.exec(select(func.count()).select_from(Image).where(Image.project_id == b.id)).one()
    n_done = session.exec(
        select(func.count())
        .select_from(Image)
        .join(Analysis, col(Analysis.id) == col(Image.current_analysis_id))
        .where(Image.project_id == b.id, Analysis.status == "done")
    ).one()
    last_upload = session.exec(select(func.max(Image.uploaded_at)).where(Image.project_id == b.id)).one()
    last_run = session.exec(
        select(func.max(Analysis.finished_at))
        .join(Image, col(Image.id) == col(Analysis.image_id))
        .where(Image.project_id == b.id)
    ).one()
    stamps = [_utc(t) for t in (b.updated_at, last_upload, last_run) if t is not None]
    return ProjectOut.model_validate(b).model_copy(
        update={"n_images": n_images, "n_analysed": n_done, "last_activity": max(stamps) if stamps else None}
    )


def _utc(t: datetime | str) -> datetime:
    """Database times are UTC; make sure each carries its zone (SQLite may hand back text)."""
    t = datetime.fromisoformat(t) if isinstance(t, str) else t
    return t if t.tzinfo else t.replace(tzinfo=UTC)


def _check_settings(session: Session, project: Project) -> None:
    settings_for(session, project)  # raises pydantic.ValidationError (-> 422) for bad overrides


@projects_router.get("")
def list_projects(
    session: SessionDep,
    site_id: int | None = None,
    q: Annotated[str | None, Query(max_length=200, description="Name contains")] = None,
) -> list[ProjectOut]:
    stmt = select(Project)
    if site_id is not None:
        stmt = stmt.where(Project.site_id == site_id)
    if q:
        stmt = stmt.where(col(Project.name).icontains(q))
    stmt = stmt.order_by(col(Project.dated_at).desc().nulls_last(), col(Project.id).desc())
    return [project_out(session, b) for b in session.exec(stmt).all()]


@projects_router.post("", status_code=201)
def create_project(body: ProjectIn, session: SessionDep) -> ProjectOut:
    if body.site_id is not None:
        get_or_404(session, Site, body.site_id, "Site")
    b = Project(**body.model_dump())
    _check_settings(session, b)
    session.add(b)
    session.commit()
    session.refresh(b)
    return project_out(session, b)


@projects_router.get("/{project_id}")
def get_project(project_id: int, session: SessionDep) -> ProjectOut:
    return project_out(session, get_or_404(session, Project, project_id, "Project"))


@projects_router.patch("/{project_id}")
def update_project(project_id: int, body: ProjectPatch, session: SessionDep) -> ProjectOut:
    b = get_or_404(session, Project, project_id, "Project")
    data = body.model_dump(exclude_unset=True)
    if data.get("site_id") is not None:
        get_or_404(session, Site, data["site_id"], "Site")
    for k, v in data.items():
        if v is None and k not in ("site_id", "dated_at"):  # only these can be cleared
            continue
        setattr(b, k, v)
    _check_settings(session, b)
    b.updated_at = utcnow()
    session.add(b)
    session.commit()
    session.refresh(b)
    return project_out(session, b)


def files_of(session: Session, images: list[Image]) -> tuple[list[int], list[tuple[str, str]]]:
    """Analysis folders and photo files to remove with ``images`` (collect before deleting rows)."""
    ids = [im.id for im in images]
    analyses = list(session.exec(select(Analysis.id).where(col(Analysis.image_id).in_(ids))).all())
    photos: list[tuple[str, str]] = []
    for im in images:
        shared = session.exec(
            select(func.count())
            .select_from(Image)
            .where(Image.sha256 == im.sha256, col(Image.id).notin_(ids))
        ).one()
        if not shared and (im.sha256, im.mime) not in photos:
            photos.append((im.sha256, im.mime))
    return analyses, photos


def remove_files(storage: Storage, analyses: list[int], photos: list[tuple[str, str]]) -> None:
    for aid in analyses:
        storage.remove_analysis(aid)
    for sha, mime in photos:
        storage.remove_image(sha, mime)


@projects_router.delete("/{project_id}", status_code=204)
def delete_project(project_id: int, session: SessionDep, storage: StorageDep) -> Response:
    b = get_or_404(session, Project, project_id, "Project")
    images = list(session.exec(select(Image).where(Image.project_id == project_id)).all())
    active = session.exec(
        select(func.count())
        .select_from(Job)
        .where(col(Job.image_id).in_([i.id for i in images]), col(Job.status).in_(("queued", "running")))
    ).one()
    if active:
        raise ServiceError("Photos of this project are still being analysed: cancel those jobs first.")
    files = files_of(session, images)
    session.delete(b)  # photos, references, analyses and jobs follow by cascade
    session.commit()
    remove_files(storage, *files)
    return Response(status_code=204)


@projects_router.get("/{project_id}/results")
def get_project_results(project_id: int, session: SessionDep, storage: StorageDep) -> ProjectResultsOut:
    """Project PSD merged from the current analysis of every included photo (computed on request)."""
    b = get_or_404(session, Project, project_id, "Project")
    return ProjectResultsOut.model_validate(project_results(session, storage, b))


@projects_router.post("/{project_id}/analyze", status_code=202)
def analyze_project(
    project_id: int,
    session: SessionDep,
    body: AnalysisIn | None = None,
    force: Annotated[bool, Query(description="Also re-run photos that already have results")] = False,
) -> QueueOut:
    """Queue every included photo with no result yet (or all of them with ``force``).

    A photo with no scale reference gets the default scale, unless the settings turn it off.
    """
    project = get_or_404(session, Project, project_id, "Project")
    use_default = settings_for(session, project, body.settings if body else None).scale.use_default
    queued, skipped = [], []
    for im in session.exec(select(Image).where(Image.project_id == project_id).order_by(Image.id)).all():
        reason = None
        if not im.include_in_project:
            reason = "Left out of the project"
        elif not use_default and not image_refs(session, im.id):
            reason = "No scale reference"
        else:
            busy = session.exec(
                select(func.count())
                .select_from(Job)
                .where(Job.image_id == im.id, col(Job.status).notin_(TERMINAL))
            ).one()
            cur = session.get(Analysis, im.current_analysis_id) if im.current_analysis_id else None
            if busy:
                reason = "Already queued"
            elif cur is not None and cur.status == "done" and not force:
                reason = "Already analysed"
        if reason:
            skipped.append({"image_id": im.id, "filename": im.filename, "reason": reason})
            continue
        a, job = queue_analysis(session, im, body.settings if body else None)
        queued.append(AnalysisOut.model_validate(a).model_copy(update={"job": JobOut.model_validate(job)}))
    return QueueOut.model_validate({"queued": queued, "skipped": skipped})


images_router = APIRouter(tags=["images"])

MAX_FILE_BYTES = 200 * 1024 * 1024
IMMUTABLE = {"Cache-Control": "public, max-age=31536000, immutable"}


def image_out(session: Session, im: Image) -> ImageOut:
    n_refs = session.exec(
        select(func.count()).select_from(ScaleRefRow).where(ScaleRefRow.image_id == im.id)
    ).one()
    job = session.exec(select(Job).where(Job.image_id == im.id).order_by(col(Job.id).desc())).first()
    cur = session.get(Analysis, im.current_analysis_id) if im.current_analysis_id else None
    if job is not None and job.status not in TERMINAL:
        status = job.status
    elif cur is not None and cur.status == "done":
        status = "done"
    elif job is not None:
        status = job.status
    else:
        status = "new"
    return ImageOut.model_validate(im).model_copy(
        update={"n_refs": n_refs, "status": status, "job": JobOut.model_validate(job) if job else None}
    )


def _taken_at(exif: dict) -> datetime | None:
    v = exif.get("taken_at")
    if not v:
        return None
    try:
        dt = datetime.fromisoformat(str(v))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)  # camera clocks carry no zone: kept as wall time


@images_router.get("/projects/{project_id}/images")
def list_images(project_id: int, session: SessionDep) -> list[ImageOut]:
    get_or_404(session, Project, project_id, "Project")
    rows = session.exec(select(Image).where(Image.project_id == project_id).order_by(Image.id)).all()
    return [image_out(session, im) for im in rows]


@images_router.post("/projects/{project_id}/images", status_code=201, max_body_size=2 * 1024**3)
def upload_images(
    project_id: int,
    files: Annotated[list[UploadFile], File(description="Photos (JPEG, PNG, WebP, HEIC, TIFF)")],
    session: SessionDep,
    storage: StorageDep,
    defaults: Annotated[
        bool, Query(description="Give each new photo the default scale and analysis area")
    ] = True,
    analyze: Annotated[
        bool, Query(description="Also start detecting the fragments of each new photo")
    ] = False,
) -> UploadOut:
    """Add photos to a project. The format is read from the content, not the file name.

    Each new photo gets the defaults of the Scale and Area steps: the scale objects found in it (or the default
    scale) and the whole photo less what is found to leave out. With ``analyze``, detection starts too.
    """
    project = get_or_404(session, Project, project_id, "Project")
    st = settings_for(session, project)
    images: list[ImageOut] = []
    errors: list[UploadError] = []
    for f in files:
        name = Path(f.filename or "photo").name[:255] or "photo"
        data = f.file.read(MAX_FILE_BYTES + 1)
        if len(data) > MAX_FILE_BYTES:
            errors.append(UploadError(filename=name, error="The file is larger than 200 MB."))
            continue
        try:
            img = load_image(data)
        except UnsupportedImage as exc:
            errors.append(UploadError(filename=name, error=str(exc)))
            continue
        dup = session.exec(
            select(Image).where(Image.project_id == project_id, Image.sha256 == img.sha256)
        ).first()
        if dup is not None:  # same photo again: return the existing record
            images.append(image_out(session, dup))
            continue
        storage.save_image(data, img)
        exif = jsonable(img.exif)
        row = Image(
            project_id=project_id,
            filename=name,
            sha256=img.sha256,
            mime=img.mime,
            width=img.width,
            height=img.height,
            exif=exif,
            taken_at=_taken_at(exif),
        )
        session.add(row)
        session.flush()
        if exif:
            session.add(
                SensorRecord(
                    project_id=project_id,
                    image_id=row.id,
                    source="exif",
                    kind="photo",
                    recorded_at=row.taken_at,
                    payload=exif,
                )
            )
        session.commit()
        session.refresh(row)
        if defaults or analyze:
            try:
                apply_defaults(session, storage, row, st, scale=True, area=True, detect=analyze)
            except ServiceError as exc:  # the photo is kept; detection can be started from the workspace
                errors.append(UploadError(filename=name, error=f"Added, but not analysed: {exc}"))
        images.append(image_out(session, row))
    if not images and errors:
        raise HTTPException(status_code=415, detail="; ".join(f"{e.filename}: {e.error}" for e in errors))
    return UploadOut(images=images, errors=errors)


@images_router.get("/images/{image_id}")
def get_image(image_id: int, session: SessionDep) -> ImageOut:
    return image_out(session, get_or_404(session, Image, image_id, "Photo"))


@images_router.patch("/images/{image_id}")
def update_image(image_id: int, body: ImagePatch, session: SessionDep) -> ImageOut:
    im = get_or_404(session, Image, image_id, "Photo")
    data = body.model_dump(exclude_unset=True)
    if "roi" in data:
        roi = data.pop("roi") or {"include": [], "exclude": []}

        def clip(polys: list) -> list:
            return [[(min(max(x, 0.0), im.width), min(max(y, 0.0), im.height)) for x, y in p] for p in polys]

        exclude = clip(roi.get("exclude", []))
        labels = [str(v) for v in (roi.get("exclude_labels") or [])][: len(exclude)]
        im.roi = {
            "include": clip(roi.get("include", [])),
            "exclude": exclude,
            "exclude_labels": labels + [""] * (len(exclude) - len(labels)),
            "source": "user",  # edited: never replaced by the default area
        }
    if "current_analysis_id" in data:
        aid = data.pop("current_analysis_id")
        if aid is not None:
            a = get_or_404(session, Analysis, aid, "Analysis")
            if a.image_id != im.id or a.status != "done":
                raise ServiceError("Only a finished analysis of this photo can be made current.", 422)
        im.current_analysis_id = aid
    for k, v in data.items():
        if v is None and k != "weight":
            continue
        setattr(im, k, v)
    session.add(im)
    session.commit()
    session.refresh(im)
    return image_out(session, im)


@images_router.delete("/images/{image_id}", status_code=204)
def delete_image(image_id: int, session: SessionDep, storage: StorageDep) -> Response:
    im = get_or_404(session, Image, image_id, "Photo")
    busy = session.exec(
        select(func.count()).select_from(Job).where(Job.image_id == im.id, col(Job.status).notin_(TERMINAL))
    ).one()
    if busy:
        raise ServiceError("This photo is being analysed: cancel the job first.")
    files = files_of(session, [im])
    session.delete(im)
    session.commit()
    remove_files(storage, *files)
    return Response(status_code=204)


def _file(path: Path, media_type: str, filename: str | None = None) -> FileResponse:
    if not path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path, media_type=media_type, filename=filename, headers=IMMUTABLE)


@images_router.get("/images/{image_id}/preview", response_class=FileResponse)
def image_preview(image_id: int, session: SessionDep, storage: StorageDep) -> FileResponse:
    """Upright JPEG, at most 2048 px on the long side (what the workspace displays)."""
    im = get_or_404(session, Image, image_id, "Photo")
    return _file(storage.preview(im.sha256), "image/jpeg")


@images_router.get("/images/{image_id}/thumb", response_class=FileResponse)
def image_thumb(image_id: int, session: SessionDep, storage: StorageDep) -> FileResponse:
    im = get_or_404(session, Image, image_id, "Photo")
    return _file(storage.thumb(im.sha256), "image/jpeg")


@images_router.get("/images/{image_id}/original", response_class=FileResponse)
def image_original(image_id: int, session: SessionDep, storage: StorageDep) -> FileResponse:
    im = get_or_404(session, Image, image_id, "Photo")
    return _file(storage.original(im.sha256, im.mime), im.mime, filename=im.filename)


@images_router.post("/images/{image_id}/defaults")
def use_defaults(image_id: int, body: DefaultsIn, session: SessionDep, storage: StorageDep) -> DefaultsOut:
    """Use the defaults for steps of a photo: what *Skip* does in the workspace.

    Scale: the scale objects found automatically, else the default scale. Area: the whole photo less what is
    found to leave out. Detection: the default engine. Without ``replace``, a scale or area the photo already
    has is kept.
    """
    im = get_or_404(session, Image, image_id, "Photo")
    st = settings_for(session, session.get(Project, im.project_id))
    done = apply_defaults(
        session, storage, im, st, scale=body.scale, area=body.area, detect=body.detect, replace=body.replace
    )
    return DefaultsOut(
        image=image_out(session, im),
        messages=done.messages,
        job=JobOut.model_validate(done.job) if done.job else None,
    )


@images_router.post("/images/{image_id}/area-suggestions")
def area_suggestions(image_id: int, session: SessionDep, storage: StorageDep) -> list[AreaSuggestion]:
    """Proposed exclusions (hi-vis clothing, hands, sky, roads and open ground), in photo pixels."""
    im = get_or_404(session, Image, image_id, "Photo")
    prev = load_image(storage.preview(im.sha256)).rgb
    s = prev.shape[1] / im.width
    field = area_scale(session, im, settings_for(session, session.get(Project, im.project_id)))
    return [AreaSuggestion(**sg.to_dict()) for sg in suggest_exclusions(prev, s, field=field)]


scale_router = APIRouter(tags=["scale"])


def _rows(session: Session, image_id: int) -> list[ScaleRefRow]:
    return list(
        session.exec(
            select(ScaleRefRow).where(ScaleRefRow.image_id == image_id).order_by(ScaleRefRow.id)
        ).all()
    )


def _rgb(storage: Storage, im: Image) -> np.ndarray:
    return load_image(storage.original(im.sha256, im.mime)).rgb


@scale_router.get("/images/{image_id}/scale-refs")
def list_refs(image_id: int, session: SessionDep) -> list[ScaleRefOut]:
    get_or_404(session, Image, image_id, "Photo")
    return [ScaleRefOut.model_validate(r) for r in _rows(session, image_id)]


def _clicked_ball(
    session: Session, storage: Storage, im: Image, body: SphereRefIn, color: str
) -> EllipseCandidate:
    """The ball under a click; refused when there is none, or when it is a reference already."""
    reach = min(body.reach_px, 0.05 * max(im.width, im.height))
    c = sphere_at(_rgb(storage, im), body.cx, body.cy, color, reach)
    if c is None:
        raise ServiceError(
            f"No {color} ball was found at this point. Click or tap the ball itself, or drag from its centre to its edge.",
            422,
        )
    for r in _rows(session, im.id):
        if r.kind == "sphere" and math.hypot(r.x - c.cx, r.y - c.cy) < c.major / 2:
            raise ServiceError("This ball is already marked. Change its diameter under References.", 409)
    return c


@scale_router.post("/images/{image_id}/scale-refs", status_code=201)
def add_ref(image_id: int, body: ScaleRefIn, session: SessionDep, storage: StorageDep) -> ScaleRefOut:
    """Add a reference drawn in the photo (coordinates in photo pixels). It replaces the default scale.

    A ball without a radius is one that was clicked: its outline is found by the ball colour in the settings.
    """
    im = get_or_404(session, Image, image_id, "Photo")
    sc = settings_for(session, session.get(Project, im.project_id)).scale
    try:
        if isinstance(body, SphereRefIn):
            d = body.diameter_m or sc.sphere_diameter_m
            if body.radius_px is None:
                c = _clicked_ball(session, storage, im, body, sc.sphere_color)
            elif body.snap:
                c = snap_sphere(_rgb(storage, im), body.cx, body.cy, body.radius_px)
            else:
                c = None
            if c is not None and (c.refined or body.radius_px is None):
                ref = sphere_ref(c.cx, c.cy, c.minor, d, major_px=c.major, angle=c.angle, source="manual")
                ref.meta["snapped"] = True
            else:
                ref = sphere_ref(body.cx, body.cy, 2 * body.radius_px, d, source="manual")
                ref.meta["snapped"] = False
        elif isinstance(body, LineRefIn):
            ref = line_ref(body.x1, body.y1, body.x2, body.y2, body.length_m or sc.line_length_m)
        elif isinstance(body, ArucoRefIn):
            ref = aruco_ref_from_corners(
                np.asarray(body.corners, float), body.marker_size_m or sc.aruco_marker_m
            )
            ref.meta["source"] = "manual"
        else:
            assert isinstance(body, ManualRefIn)
            ref = ScaleRef("manual", body.x, body.y, body.k, meta={"source": "manual"})
    except ServiceError:
        raise
    except ValueError as exc:
        raise ServiceError(str(exc), 422) from exc
    drop_default_refs(session, im.id)
    row = ref_row(im.id, ref, "manual")
    session.add(row)
    session.flush()
    sync_object_exclusions(session, im)
    session.commit()
    session.refresh(row)
    return ScaleRefOut.model_validate(row)


@scale_router.post("/images/{image_id}/scale-refs/scene-widths")
def set_scale_by_hand(image_id: int, body: ScaleByHandIn, session: SessionDep) -> ScaleFieldOut:
    """Set the scale by hand from the width of the scene along the top and bottom edges of the photo.

    Replaces every reference of the photo. The scale changes linearly from the top edge to the bottom edge
    (perspective of a photo looking down a slope).
    """
    im = get_or_404(session, Image, image_id, "Photo")
    for r in _rows(session, im.id):
        session.delete(r)
    try:
        refs = edge_refs(im.width, im.height, body.top_width_m, body.bottom_width_m, "manual")
    except ValueError as exc:
        raise ServiceError(str(exc), 422) from exc
    session.add_all(ref_row(im.id, r, "manual") for r in refs)
    session.flush()
    sync_object_exclusions(session, im)
    session.commit()
    return scale_field_out(session, im)


@scale_router.patch("/scale-refs/{ref_id}")
def set_ball_size(ref_id: int, body: BallSizeIn, session: SessionDep) -> list[ScaleRefOut]:
    """Set the real diameter of a ball, or of every ball of the photo. Returns the balls changed.

    The scale follows at once. Detections already made keep the scale they were measured with.
    """
    row = get_or_404(session, ScaleRefRow, ref_id, "Scale reference")
    if row.kind != "sphere":
        raise ServiceError("Only a ball has a diameter.", 422)
    rows = [r for r in _rows(session, row.image_id) if r.kind == "sphere"] if body.all_balls else [row]
    for r in rows:
        r.k = r.meta["minor_px"] / body.diameter_m
        r.meta = {**r.meta, "diameter_m": body.diameter_m}
        session.add(r)
    session.commit()
    for r in rows:
        session.refresh(r)
    return [ScaleRefOut.model_validate(r) for r in rows]


@scale_router.delete("/scale-refs/{ref_id}", status_code=204)
def delete_ref(ref_id: int, session: SessionDep) -> Response:
    row = get_or_404(session, ScaleRefRow, ref_id, "Scale reference")
    im = session.get(Image, row.image_id)
    session.delete(row)
    session.flush()
    if im is not None:
        sync_object_exclusions(session, im)
    session.commit()
    return Response(status_code=204)


@scale_router.post("/images/{image_id}/scale-refs/detect")
def detect_refs(image_id: int, body: DetectIn, session: SessionDep, storage: StorageDep) -> DetectOut:
    """Find the scale balls (by colour) or ArUco markers automatically. Found ones replace the default scale."""
    im = get_or_404(session, Image, image_id, "Photo")
    sc = settings_for(session, session.get(Project, im.project_id)).scale
    rgb = _rgb(storage, im)
    if body.kind == "sphere":
        color = body.color or sc.sphere_color
        d = body.diameter_m or sc.sphere_diameter_m
        cands = detect_spheres(rgb, color, max_count=body.max_count)
        refs = [
            sphere_ref(c.cx, c.cy, c.minor, d, major_px=c.major, angle=c.angle, source="auto") for c in cands
        ]
        what = f"{color} ball"
    else:
        try:
            refs = detect_aruco(rgb, body.marker_size_m or sc.aruco_marker_m, sc.aruco_dictionary)[
                : body.max_count
            ]
        except (RuntimeError, AttributeError) as exc:
            raise ServiceError(str(exc), 422) from exc
        what = "marker"
    if refs:
        drop_default_refs(session, im.id)
    if body.replace and refs:
        old = session.exec(
            select(ScaleRefRow).where(
                ScaleRefRow.image_id == im.id,
                ScaleRefRow.source == "auto",
                col(ScaleRefRow.kind) == body.kind,
            )
        ).all()
        for r in old:
            session.delete(r)
    rows = [ref_row(im.id, r, "auto") for r in refs]
    session.add_all(rows)
    session.flush()
    sync_object_exclusions(session, im)
    session.commit()
    for r in rows:
        session.refresh(r)
    n = len(rows)
    msg = f"Found {n} {what}{'s' if n != 1 else ''}." if n else f"No {what} found: place the scale by hand."
    return DetectOut(found=n, refs=[ScaleRefOut.model_validate(r) for r in rows], message=msg)


def _source(rows: list[ScaleRefRow]) -> str:
    if all(r.source == DEFAULT for r in rows):
        return "default"
    return "hand" if all(r.kind == "manual" for r in rows) else "objects"


def scale_field_out(session: Session, im: Image) -> ScaleFieldOut:
    rows = _rows(session, im.id)
    refs = image_refs(session, im.id)
    if not refs:
        return ScaleFieldOut(ok=False, n_refs=0, error="No scale reference yet.")
    model = settings_for(session, session.get(Project, im.project_id)).scale.model
    try:
        fld = scale_field_for(refs, im, model)
    except ValueError as exc:
        return ScaleFieldOut(ok=False, n_refs=len(refs), error=str(exc))
    k_min, k_max = fld.range_over(im.height, im.width)
    cx = (im.width - 1) / 2
    k_top, k_bottom = fld.k(cx, 0.0), fld.k(cx, im.height - 1.0)
    return ScaleFieldOut.model_validate(
        jsonable(
            {
                "ok": True,
                "n_refs": len(refs),
                "model": fld.model,
                "a": fld.a,
                "bx": fld.bx,
                "by": fld.by,
                "loo_rel": fld.loo_rel,
                "residuals_rel": fld.residuals_rel,
                "warnings": fld.warnings,
                "k_min": k_min,
                "k_max": k_max,
                "source": _source(rows),
                "top_width_m": im.width / k_top if k_top > 0 else None,
                "bottom_width_m": im.width / k_bottom if k_bottom > 0 else None,
            }
        )
    )


@scale_router.get("/images/{image_id}/scale-field")
def get_scale_field(image_id: int, session: SessionDep) -> ScaleFieldOut:
    """Scale over the photo, k(x, y) = a + bx*x + by*y px/m, fitted to the references."""
    return scale_field_out(session, get_or_404(session, Image, image_id, "Photo"))


analyses_router = APIRouter(tags=["analyses"])
IMMUTABLE = {"Cache-Control": "public, max-age=31536000, immutable"}


def analysis_out(session: Session, a: Analysis) -> AnalysisOut:
    job = latest_job(session, a.id)
    return AnalysisOut.model_validate(a).model_copy(
        update={"job": JobOut.model_validate(job) if job else None}
    )


def _done(session: Session, analysis_id: int) -> Analysis:
    a = get_or_404(session, Analysis, analysis_id, "Analysis")
    if a.status != "done":
        raise ServiceError(f"Analysis {analysis_id} is {a.status}, not finished.")
    return a


@analyses_router.post("/images/{image_id}/analyses", status_code=202)
def create_analysis(image_id: int, session: SessionDep, body: AnalysisIn | None = None) -> AnalysisOut:
    """Queue detection and measurement of the photo with its current scale and area."""
    im = get_or_404(session, Image, image_id, "Photo")
    a, _ = queue_analysis(session, im, body.settings if body else None)
    return analysis_out(session, a)


@analyses_router.get("/images/{image_id}/analyses")
def list_analyses(image_id: int, session: SessionDep) -> list[AnalysisOut]:
    get_or_404(session, Image, image_id, "Photo")
    rows = session.exec(
        select(Analysis).where(Analysis.image_id == image_id).order_by(col(Analysis.revision).desc())
    )
    return [analysis_out(session, a) for a in rows.all()]


@analyses_router.get("/analyses/{analysis_id}")
def get_analysis(analysis_id: int, session: SessionDep) -> AnalysisOut:
    return analysis_out(session, get_or_404(session, Analysis, analysis_id, "Analysis"))


@analyses_router.post("/analyses/{analysis_id}/remeasure", status_code=202)
def remeasure(analysis_id: int, session: SessionDep, body: AnalysisIn | None = None) -> AnalysisOut:
    """New revision with the same outlines, re-measured with the current scale, area and settings."""
    parent = _done(session, analysis_id)
    im = get_or_404(session, Image, parent.image_id, "Photo")
    a, _ = queue_analysis(session, im, body.settings if body else None, kind="measure", parent=parent)
    return analysis_out(session, a)


@analyses_router.post("/analyses/{analysis_id}/edits", status_code=201)
def edit(analysis_id: int, body: EditIn, session: SessionDep, storage: StorageDep) -> AnalysisOut:
    """Apply hand edits (delete, merge, split, outline). The edited outlines are measured at once and become a new
    revision, which is now the photo's current analysis; making the parent current again undoes the edit."""
    parent = _done(session, analysis_id)
    a = edit_analysis(session, storage, parent, [op.model_dump() for op in body.ops])
    return analysis_out(session, a)


def _analysis_file(storage: Storage, analysis_id: int, name: str, media_type: str) -> FileResponse:
    path = storage.analysis_file(analysis_id, name)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"{name} is not available for analysis {analysis_id}")
    return FileResponse(path, media_type=media_type, headers=IMMUTABLE)


@analyses_router.get("/analyses/{analysis_id}/overlay.png", response_class=FileResponse)
def overlay(analysis_id: int, session: SessionDep, storage: StorageDep) -> FileResponse:
    """Transparent overlay (outlines, fills by size, voids) at working resolution, to lay over the preview."""
    _done(session, analysis_id)
    return _analysis_file(storage, analysis_id, "overlay.png", "image/png")


@analyses_router.get("/analyses/{analysis_id}/labels.png", response_class=FileResponse)
def labels_png(analysis_id: int, session: SessionDep, storage: StorageDep) -> FileResponse:
    """Label map for hit-testing: fragment id = R + 256*G + 65536*B (0 = none, 0xFFFFFF = void)."""
    _done(session, analysis_id)
    path = storage.analysis_file(analysis_id, "labels.png")
    if not path.exists():
        try:
            labels, _ = storage.load_labels(analysis_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="The label map is missing") from exc
        atomic_write(path, encode_labels_png(labels))
    return _analysis_file(storage, analysis_id, "labels.png", "image/png")


@analyses_router.get("/analyses/{analysis_id}/fragments")
def fragments(analysis_id: int, session: SessionDep, storage: StorageDep) -> FragmentsOut:
    a = _done(session, analysis_id)
    try:
        table, w = storage.load_fragments(analysis_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="The fragment table is missing") from exc
    rows = [FragmentRow(**r, ht_weight=float(wt)) for r, wt in zip(table.to_rows(), w, strict=True)]
    return FragmentsOut(
        analysis_id=a.id, count=len(rows), working_scale=float(a.meta.get("working_scale", 1.0)), items=rows
    )


@analyses_router.get("/analyses/{analysis_id}/results")
def results(analysis_id: int, session: SessionDep, storage: StorageDep) -> ResultsOut:
    """PSD of this photo alone, fitted with the project's current curve and model settings."""
    a = _done(session, analysis_id)
    return ResultsOut.model_validate(photo_results(session, storage, a))


jobs_router = APIRouter(prefix="/jobs", tags=["jobs"])
POLL_S = 0.5
KEEPALIVE_S = 15.0


@jobs_router.get("")
def list_jobs(
    session: SessionDep,
    status: Annotated[list[JobStatus] | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> list[JobOut]:
    stmt = select(Job)
    if status:
        stmt = stmt.where(col(Job.status).in_(status))
    stmt = stmt.order_by(col(Job.id).desc()).limit(limit)
    return [JobOut.model_validate(j) for j in session.exec(stmt).all()]


def _snapshot(eng: Engine, ids: list[int] | None) -> list[JobOut]:
    with Session(eng) as s:
        stmt = select(Job)
        if ids is not None:
            stmt = stmt.where(col(Job.id).in_(ids))
        else:
            recent = utcnow() - timedelta(seconds=30)
            stmt = stmt.where(col(Job.status).in_(("queued", "running")) | (col(Job.updated_at) > recent))
        return [JobOut.model_validate(j) for j in s.exec(stmt.order_by(Job.id)).all()]


@jobs_router.get("/events", response_class=EventSourceResponse)
async def job_events(
    request: Request,
    ids: Annotated[str | None, Query(pattern=r"^\d+(,\d+)*$", description="Comma-separated job ids")] = None,
) -> AsyncIterable[ServerSentEvent]:
    """``job`` events whenever a job changes. With ``ids`` the stream ends (``end`` event) once all
    of those jobs have finished; without, it follows all active jobs until the client leaves."""
    eng = request.app.state.engine
    wanted = sorted({int(x) for x in ids.split(",")}) if ids else None
    sent: dict[int, tuple] = {}
    last = time.monotonic()
    while True:
        jobs = await asyncify(_snapshot)(eng, wanted)
        for j in jobs:
            key = (j.status, j.progress, j.message, j.updated_at)
            if sent.get(j.id) != key:
                sent[j.id] = key
                last = time.monotonic()
                yield ServerSentEvent(data=j.model_dump(mode="json"), event="job", id=str(j.id))
        if wanted is not None and all(j.status in TERMINAL for j in jobs):
            yield ServerSentEvent(data={"ids": wanted}, event="end")
            return
        if time.monotonic() - last > KEEPALIVE_S:
            last = time.monotonic()
            yield ServerSentEvent(comment="keep-alive")
        await asyncio.sleep(POLL_S)


@jobs_router.get("/{job_id}")
def get_job(job_id: int, session: SessionDep) -> JobOut:
    return JobOut.model_validate(get_or_404(session, Job, job_id, "Job"))


@jobs_router.post("/{job_id}/cancel")
def cancel_job(job_id: int, session: SessionDep) -> JobOut:
    """Queued jobs stop at once; running ones at their next progress step."""
    return JobOut.model_validate(request_cancel(session, get_or_404(session, Job, job_id, "Job")))


sensors_router = APIRouter(tags=["sensors"])


def _in_utc(records: list[ParsedRecord], offset_min: int = 0) -> list[ParsedRecord]:
    """Times without a zone (most spreadsheets) are read at the given UTC offset, then kept in UTC."""
    zone = timezone(timedelta(minutes=offset_min))
    for r in records:
        if r.recorded_at is not None:
            t = r.recorded_at if r.recorded_at.tzinfo else r.recorded_at.replace(tzinfo=zone)
            r.recorded_at = t.astimezone(UTC)
    return records


@sensors_router.get("/sensor-adapters")
def get_adapters() -> list[SensorAdapterOut]:
    """Sources the app can read: automatic ones (photo EXIF) and file formats for imports."""
    return [SensorAdapterOut(**a.describe()) for a in adapters()]


@sensors_router.post("/sensor-records/import")
def import_file(
    session: SessionDep,
    file: Annotated[UploadFile, File(description="CSV table (payload tonnes, sieving) or JSON records")],
    project_id: Annotated[int | None, Form(description="Project for rows that name none")] = None,
    utc_offset_min: Annotated[
        int,
        Form(
            ge=-840,
            le=840,
            description="UTC offset of times without a zone, in minutes (e.g. -300 for UTC-5)",
        ),
    ] = 0,
) -> ImportOut:
    """Import a file. Rows naming a project go to that project; the others go to ``project_id``.
    Rows that cannot be used are skipped and listed with the reason."""
    default = get_or_404(session, Project, project_id, "Project") if project_id is not None else None
    name = file.filename or "file"
    adapter = adapter_for(name)
    if adapter is None:
        raise ServiceError(f"Cannot import {name}: use a .csv table or a .json file of records.", 415)
    try:
        records = adapter.parse(file.file.read(), name)
    except SensorDataError as exc:
        raise ServiceError(f"{name}: {exc}", 422) from exc
    if not records:
        raise ServiceError(f"{name} holds no rows to import.", 422)
    records = _in_utc(records, utc_offset_min)
    return ImportOut(adapter=adapter.name, **import_records(session, records, adapter.name, default))


@sensors_router.post("/sensor-records")
def post_records(
    body: SensorRecordsIn,
    session: SessionDep,
    project_id: Annotated[int | None, Query(description="Project for records that name none")] = None,
) -> ImportOut:
    """The feed for other systems (payload, sieving, drones, ...): same rules as a JSON file import.
    Send times with their zone (ISO 8601); times without one are taken as UTC."""
    default = get_or_404(session, Project, project_id, "Project") if project_id is not None else None
    try:
        records = records_from([r.model_dump() for r in body.records])
    except SensorDataError as exc:
        raise ServiceError(str(exc), 422) from exc
    return ImportOut(adapter="api", **import_records(session, _in_utc(records), "api", default))


@sensors_router.get("/projects/{project_id}/sensor-records")
def get_records(
    project_id: int,
    session: SessionDep,
    kind: Annotated[str | None, Query(max_length=40, description="Only records of this kind")] = None,
) -> list[SensorRecordOut]:
    get_or_404(session, Project, project_id, "Project")
    return [SensorRecordOut.model_validate(r) for r in list_records(session, project_id, kind)]


@sensors_router.delete("/sensor-records/{record_id}", status_code=204)
def delete_record(record_id: int, session: SessionDep) -> Response:
    """Remove a record. What it set (a photo weight) stays until changed directly."""
    r = get_or_404(session, SensorRecord, record_id, "Record")
    session.delete(r)
    session.commit()
    return Response(status_code=204)


trends_router = APIRouter(tags=["trends"])


@trends_router.get("/trends")
def get_trends(session: SessionDep, storage: StorageDep, site_id: int | None = None) -> TrendsOut:
    """Every project in date order with its P50, P80, mean size and fines."""
    if site_id is not None:
        get_or_404(session, Site, site_id, "Site")
    return TrendsOut.model_validate(trends(session, storage, site_id))


exports_router = APIRouter(prefix="/projects", tags=["exports"])

XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
OffsetQuery = Annotated[
    int,
    Query(ge=-840, le=840, description="Minutes east of UTC for the times shown (the browser's time zone)"),
]


def _attachment(name: str, project_id: int, suffix: str) -> dict[str, str]:
    """Content-Disposition with an ASCII file name and the full name (RFC 6266) for browsers that read it."""
    full = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", name).strip(" .") or f"project-{project_id}"
    plain = unicodedata.normalize("NFKD", full).encode("ascii", "ignore").decode()
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", plain).strip("._") or f"project-{project_id}"
    return {
        "Content-Disposition": f'attachment; filename="{stem}_{suffix}"; '
        f"filename*=UTF-8''{quote(f'{full}_{suffix}', safe='')}"
    }


@exports_router.get(
    "/{project_id}/export.xlsx",
    response_class=Response,
    responses={200: {"content": {XLSX: {}}, "description": "Excel workbook"}},
)
def export_xlsx(
    project_id: int, session: SessionDep, storage: StorageDep, utc_offset_min: OffsetQuery = 0
) -> Response:
    """Excel workbook: summary, grading curve with a log-scale chart, photos, fragments, imported data, settings."""
    b = get_or_404(session, Project, project_id, "Project")
    bundle = build_bundle(session, storage, b, tz_offset_min=utc_offset_min)
    return Response(
        workbook_bytes(bundle), media_type=XLSX, headers=_attachment(b.name, b.id, "granulometry.xlsx")
    )


@exports_router.get(
    "/{project_id}/export/{table}.csv",
    response_class=Response,
    responses={200: {"content": {"text/csv": {}}, "description": "CSV table"}},
)
def export_csv(
    project_id: int,
    table: Literal["curve", "photos", "fragments", "records"],
    session: SessionDep,
    storage: StorageDep,
    utc_offset_min: OffsetQuery = 0,
) -> Response:
    """One table as CSV (comma-separated, decimal point, UTF-8): the grading curve, the photos, every fragment
    or the imported data."""
    b = get_or_404(session, Project, project_id, "Project")
    bundle = build_bundle(session, storage, b, tz_offset_min=utc_offset_min, fragments=table == "fragments")
    return Response(
        project_csv(bundle, table),
        media_type="text/csv; charset=utf-8",
        headers=_attachment(b.name, b.id, f"{table}.csv"),
    )


@exports_router.get(
    "/{project_id}/export.json",
    response_class=Response,
    responses={200: {"content": {"application/json": {}}, "description": "Everything, in SI units"}},
)
def export_json(
    project_id: int,
    session: SessionDep,
    storage: StorageDep,
    fragments: Annotated[bool, Query(description="Include every fragment's measurements")] = True,
) -> Response:
    """Results, photos, fragments, imported data, settings and provenance, in metres and fractions."""
    b = get_or_404(session, Project, project_id, "Project")
    bundle = build_bundle(session, storage, b, fragments=fragments)
    return Response(
        json.dumps(bundle, ensure_ascii=False, indent=1),
        media_type="application/json",
        headers=_attachment(b.name, b.id, "granulometry.json"),
    )


@exports_router.get("/{project_id}/report", response_class=HTMLResponse)
def report(
    project_id: int,
    session: SessionDep,
    storage: StorageDep,
    utc_offset_min: OffsetQuery = 0,
    download: Annotated[bool, Query(description="Download the file instead of opening it")] = False,
) -> HTMLResponse:
    """Printable report (one self-contained HTML file): print it or save it as PDF from the browser."""
    b = get_or_404(session, Project, project_id, "Project")
    bundle = build_bundle(session, storage, b, tz_offset_min=utc_offset_min, fragments=False)
    html = render_report(bundle, report_thumbnails(storage, bundle))
    headers = _attachment(b.name, b.id, "report.html") if download else None
    return HTMLResponse(html, headers=headers)


def _validation_message(exc: ValidationError) -> str:
    parts = []
    for e in exc.errors():
        loc = ".".join(str(x) for x in e.get("loc", ()))
        parts.append(f"{loc}: {e.get('msg')}" if loc else str(e.get("msg")))
    return "Invalid settings: " + "; ".join(parts)


class UICacheHeaders:
    """Cache headers for the built UI; API responses are left as they are.

    Vite names every file under /assets/ by its content hash, so those can be kept for a year. The pages
    themselves (index.html, served for every UI route) must be checked on each visit, or a browser keeps
    an old UI after an update: without a Cache-Control header it caches them for a while on its own.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        path = scope.get("path", "") if scope["type"] == "http" else "/api/"
        if path.startswith("/api/"):
            await self.app(scope, receive, send)
            return
        hashed = path.startswith("/assets/")

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start" and message["status"] in (200, 304):
                headers = [(k, v) for k, v in message.get("headers", []) if k.lower() != b"cache-control"]
                value = b"public, max-age=31536000, immutable" if hashed else b"no-cache"
                message = {**message, "headers": [*headers, (b"cache-control", value)]}
            await send(message)

        await self.app(scope, receive, send_with_headers)


def create_app(
    *,
    db_url: str | None = None,
    data_dir: Path | str | None = None,
    frontend_dir: Path | None = FRONTEND_DIST,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        ensure_dirs()
        app.state.engine = await asyncify(init_db)(db_url)  # creates or upgrades the schema
        app.state.storage = Storage(data_dir or DATA_DIR).ensure()
        yield

    app = FastAPI(
        title="Granulo",
        summary="Rock fragmentation (particle-size distribution) from photos of blasted rock",
        version=__version__,
        lifespan=lifespan,
        max_body_size=16 * 1024 * 1024,  # photo uploads have their own, larger limit
    )

    api = APIRouter(prefix="/api/v1")
    for r in (
        meta_router,
        projects_router,
        images_router,
        scale_router,
        analyses_router,
        jobs_router,
        sensors_router,
        trends_router,
        exports_router,
    ):
        api.include_router(r)
    app.include_router(api)

    @app.exception_handler(ServiceError)
    async def _service_error(_: Request, exc: ServiceError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=exc.status_code)

    @app.exception_handler(ValidationError)
    async def _settings_error(_: Request, exc: ValidationError) -> JSONResponse:
        return JSONResponse({"detail": _validation_message(exc)}, status_code=422)

    if frontend_dir is not None and (Path(frontend_dir) / "index.html").exists():
        app.frontend("/", directory=frontend_dir)
        app.add_middleware(UICacheHeaders)
    return app


app = create_app()
