"""Request and response models of the API."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Point = tuple[float, float]
Polygon = Annotated[list[Point], Field(min_length=3, max_length=10000)]


def _aware(v: datetime | None) -> datetime | None:
    """Naive times from forms are taken as UTC."""
    if v is not None and v.tzinfo is None:
        return v.replace(tzinfo=UTC)
    return v


class _Out(BaseModel):
    model_config = ConfigDict(from_attributes=True)


# --- sites & projects ------------------------------------------------------------------
class SiteIn(BaseModel):
    name: Annotated[str, Field(min_length=1, max_length=200)]
    notes: str = ""
    settings: dict[str, Any] = Field(default_factory=dict)


class SiteOut(_Out):
    id: int
    name: str
    notes: str
    settings: dict[str, Any]
    created_at: datetime


class ProjectIn(BaseModel):
    name: Annotated[str, Field(min_length=1, max_length=200)]
    site_id: int | None = None
    dated_at: datetime | None = None
    location: str = ""
    notes: str = ""
    settings: dict[str, Any] = Field(default_factory=dict, description="Settings overrides for this project")

    _tz = field_validator("dated_at")(_aware)


class ProjectPatch(BaseModel):
    name: Annotated[str | None, Field(min_length=1, max_length=200)] = None
    site_id: int | None = None
    dated_at: datetime | None = None
    location: str | None = None
    notes: str | None = None
    settings: dict[str, Any] | None = None

    _tz = field_validator("dated_at")(_aware)


class DeleteOp(BaseModel):
    """Remove outlines that are not fragments; their area counts as unresolved material."""

    op: Literal["delete"]
    ids: Annotated[list[int], Field(min_length=1, max_length=5000)]


class MergeOp(BaseModel):
    """Join touching fragments that are really one rock."""

    op: Literal["merge"]
    ids: Annotated[list[int], Field(min_length=2, max_length=500)]


class SplitOp(BaseModel):
    """Cut the fragments a line crosses from edge to edge; points in photo pixels."""

    op: Literal["split"]
    line: Annotated[list[Point], Field(min_length=2, max_length=2000)]


class AddOp(BaseModel):
    """Outline a rock the detection missed, or redraw a wrong outline; points in photo pixels."""

    op: Literal["add"]
    polygon: Polygon


EditOp = Annotated[DeleteOp | MergeOp | SplitOp | AddOp, Field(discriminator="op")]


class EditIn(BaseModel):
    ops: Annotated[list[EditOp], Field(min_length=1, max_length=100)]


class ProjectOut(_Out):
    id: int
    name: str
    site_id: int | None
    dated_at: datetime | None
    location: str
    notes: str
    settings: dict[str, Any]
    summary: dict[str, Any]
    created_at: datetime
    updated_at: datetime
    n_images: int = 0
    n_analysed: int = 0
    last_activity: datetime | None = Field(
        default=None, description="Latest of: project edited, photo uploaded, detection finished"
    )


# --- jobs ----------------------------------------------------------------------------
JobStatus = Literal["queued", "running", "done", "failed", "cancelled"]


class JobOut(_Out):
    id: int
    kind: str
    analysis_id: int
    image_id: int
    status: JobStatus
    progress: float
    message: str
    error: str
    cancel_requested: bool
    attempts: int
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    updated_at: datetime


# --- images ----------------------------------------------------------------------------
class RoiIn(BaseModel):
    include: Annotated[list[Polygon], Field(max_length=200)] = Field(
        default_factory=list, description="Analysis area polygons in photo pixels (empty = whole photo)"
    )
    exclude: Annotated[list[Polygon], Field(max_length=500)] = Field(
        default_factory=list, description="Areas left out (people, machinery, road, scale objects...)"
    )
    exclude_labels: Annotated[list[str], Field(max_length=500)] = Field(
        default_factory=list, description="What each left-out area is ('' when drawn by hand)"
    )
    source: Literal["default", "user"] | None = Field(
        None,
        description="'default' = set automatically (whole photo less what was found to leave out); "
        "'user' = edited; none = never set",
    )


class ImageOut(_Out):
    id: int
    project_id: int
    filename: str
    sha256: str
    mime: str
    width: int
    height: int
    exif: dict[str, Any]
    taken_at: datetime | None
    uploaded_at: datetime
    roi: RoiIn
    include_in_project: bool
    weight: float | None
    notes: str
    current_analysis_id: int | None
    n_refs: int = 0
    status: Literal["new", "queued", "running", "done", "failed", "cancelled"] = "new"
    job: JobOut | None = None


class ImagePatch(BaseModel):
    roi: RoiIn | None = None
    include_in_project: bool | None = None
    weight: Annotated[float | None, Field(ge=0)] = None
    notes: str | None = None
    current_analysis_id: int | None = Field(None, description="Make an earlier revision current")


class UploadError(BaseModel):
    filename: str
    error: str


class UploadOut(BaseModel):
    images: list[ImageOut]
    errors: list[UploadError]


class AreaSuggestion(BaseModel):
    kind: str
    label: str
    polygon: list[Point]
    area_frac: float


# --- scale -----------------------------------------------------------------------------
class SphereRefIn(BaseModel):
    kind: Literal["sphere"] = "sphere"
    cx: float
    cy: float
    radius_px: Annotated[float | None, Field(gt=1)] = Field(
        None, description="Radius of the drawn circle. Without it the ball at (cx, cy) is found by its colour"
    )
    reach_px: Annotated[float, Field(ge=0)] = Field(
        0.0, description="Without a radius: how far outside the ball the point may be, in photo pixels"
    )
    diameter_m: Annotated[float | None, Field(gt=0, le=5)] = Field(
        None, description="Default: project setting"
    )
    snap: bool = Field(True, description="Fit the drawn circle to the ball's outline")


class LineRefIn(BaseModel):
    kind: Literal["line"] = "line"
    x1: float
    y1: float
    x2: float
    y2: float
    length_m: Annotated[float | None, Field(gt=0, le=100)] = Field(
        None, description="Default: project setting"
    )


class ManualRefIn(BaseModel):
    kind: Literal["manual"] = "manual"
    x: float
    y: float
    k: Annotated[float, Field(gt=0, description="Pixels per metre at (x, y)")]


class ArucoRefIn(BaseModel):
    kind: Literal["aruco"] = "aruco"
    corners: Annotated[list[Point], Field(min_length=4, max_length=4)]
    marker_size_m: Annotated[float | None, Field(gt=0, le=5)] = None


ScaleRefIn = Annotated[SphereRefIn | LineRefIn | ManualRefIn | ArucoRefIn, Field(discriminator="kind")]


class BallSizeIn(BaseModel):
    diameter_m: Annotated[float, Field(gt=0, le=5)]
    all_balls: bool = Field(False, description="Give every ball of the photo this diameter")


class ScaleRefOut(_Out):
    id: int
    image_id: int
    kind: str
    x: float
    y: float
    k: float
    sigma_rel: float
    weight: float
    meta: dict[str, Any]
    source: str
    created_at: datetime


class DetectIn(BaseModel):
    kind: Literal["sphere", "aruco"] = "sphere"
    color: Literal["magenta", "blue", "orange", "red", "yellow", "green"] | None = None
    diameter_m: Annotated[float | None, Field(gt=0, le=5)] = None
    marker_size_m: Annotated[float | None, Field(gt=0, le=5)] = None
    max_count: Annotated[int, Field(ge=1, le=12)] = 4
    replace: bool = Field(True, description="Replace earlier automatic references of this kind")


class DetectOut(BaseModel):
    found: int
    refs: list[ScaleRefOut]
    message: str


class ScaleByHandIn(BaseModel):
    """A scale set from the width of the scene along the top and bottom edges of the photo."""

    top_width_m: Annotated[float, Field(gt=0, le=1000, description="Scene width along the top edge (m)")]
    bottom_width_m: Annotated[
        float, Field(gt=0, le=1000, description="Scene width along the bottom edge (m)")
    ]


class ScaleFieldOut(BaseModel):
    ok: bool
    n_refs: int
    error: str | None = None
    model: str | None = None
    a: float | None = None
    bx: float | None = None
    by: float | None = None
    loo_rel: float | None = None
    residuals_rel: list[float | None] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    k_min: float | None = Field(None, description="Smallest scale over the photo, px/m")
    k_max: float | None = None
    source: Literal["objects", "hand", "default"] | None = Field(
        None,
        description="objects = scale objects in the photo; hand = scene widths set by hand; "
        "default = the default scale (assumed)",
    )
    top_width_m: float | None = Field(None, description="Scene width along the top edge, from the scale")
    bottom_width_m: float | None = Field(
        None, description="Scene width along the bottom edge, from the scale"
    )


class DefaultsIn(BaseModel):
    """Use the default for steps of a photo. Without ``replace`` only what is missing is filled in."""

    scale: bool = Field(False, description="Find the scale objects, or use the default scale")
    area: bool = Field(False, description="Whole photo less what is found to leave out")
    detect: bool = Field(False, description="Detect the fragments with the default engine")
    replace: bool = Field(False, description="Replace the scale / area the photo already has")


class DefaultsOut(BaseModel):
    image: ImageOut
    messages: list[str]
    job: JobOut | None = None


# --- analyses ----------------------------------------------------------------------------
class AnalysisIn(BaseModel):
    settings: dict[str, Any] = Field(default_factory=dict, description="Settings overrides for this run")


class AnalysisOut(_Out):
    id: int
    image_id: int
    revision: int
    parent_id: int | None
    kind: str
    status: JobStatus
    engine: str
    settings: dict[str, Any]
    settings_hash: str
    code_version: str
    created_at: datetime
    finished_at: datetime | None
    n_fragments: int
    timings: dict[str, Any]
    meta: dict[str, Any]
    warnings: list[str]
    quality: dict[str, Any]
    scale: dict[str, Any]
    areas: dict[str, Any]
    edit: dict[str, Any] = Field(
        default_factory=dict, description="For edit revisions: the operations applied"
    )
    error: str
    job: JobOut | None = None


class FragmentRow(BaseModel):
    id: int
    area_px: int
    area_m2: float
    cx: float
    cy: float
    k_eff: float
    major_m: float
    minor_m: float
    ecd_m: float
    feret_min_m: float
    feret_max_m: float
    orientation_deg: float
    solidity: float
    radius_m: float
    touches_edge: bool
    minor_c_m: float
    major_c_m: float
    ht_weight: float


class FragmentsOut(BaseModel):
    analysis_id: int
    count: int
    working_scale: float = Field(description="Fragment coordinates are photo pixels times this factor")
    items: list[FragmentRow]


# --- results -------------------------------------------------------------------------------
class ValueOut(BaseModel):
    value: float | None
    source: Literal["measured", "model", "none"]


class CurveOut(BaseModel):
    sizes: list[float]
    passing: list[float | None]
    measured: list[bool]
    x_min: float | None
    x_max: float | None
    method: str
    weighting: str
    warnings: list[str]


class FitOut(BaseModel):
    model: str
    name: str
    params: dict[str, float | None]
    fixed: dict[str, float | None]
    derived: dict[str, float | None]
    rmse: float | None
    r2: float | None
    ks: float | None
    n_points: int
    x_range: list[float | None]
    method: str
    success: bool
    message: str
    warnings: list[str]
    curve: list[float | None] | None = Field(
        None, description="Fitted % passing at each size of the curve grid"
    )
    rank: int | None = Field(None, description="1 = fits the measured curve best")


class BandOut(BaseModel):
    level: float
    lower: list[float | None]
    upper: list[float | None]
    size_ci: dict[str, list[float | None]]
    n_boot: int


class OutlierOut(BaseModel):
    index: int
    p50: float | None
    z: float | None
    image_id: int | None = None


class ResultsOut(BaseModel):
    curve: CurveOut
    fits: dict[str, FitOut]
    primary: str
    best: str = Field("", description="The model that fits the measured curve best")
    sizes: dict[str, ValueOut]
    mean: ValueOut = Field(description="Mean size by mass, m")
    fines: ValueOut = Field(description="Share finer than the fines size, 0 to 1")
    band: BandOut | None
    outliers: list[OutlierOut]
    warnings: list[str]
    n_photos: int
    areas: dict[str, float | None]


class PhotoSummary(BaseModel):
    index: int
    image_id: int
    analysis_id: int
    filename: str
    weight: float | None
    n_fragments: int
    x_min: float | None
    x_max: float | None
    p50: float | None
    p80: float | None
    mean: float | None
    fines: float | None
    passing: list[float | None]


class SkippedPhoto(BaseModel):
    image_id: int
    filename: str
    reason: str


class SieveRefOut(BaseModel):
    id: int
    label: str
    source: str
    recorded_at: datetime | None
    sizes: list[float] = Field(description="Sieve sizes in m")
    passing: list[float] = Field(description="Fraction passing, 0 to 1")
    p50: float | None
    p80: float | None


class ProjectResultsOut(BaseModel):
    project_id: int
    results: ResultsOut | None
    photos: list[PhotoSummary]
    skipped: list[SkippedPhoto]
    warnings: list[str]
    settings: dict[str, Any]
    reference: list[SieveRefOut] = Field(
        default_factory=list, description="Sieving results imported for this project"
    )


class QueueOut(BaseModel):
    queued: list[AnalysisOut]
    skipped: list[SkippedPhoto]


# --- sensors & external data ---------------------------------------------------------------
class SensorAdapterOut(BaseModel):
    name: str
    label: str
    description: str
    extensions: list[str]
    kinds: list[str]


class SensorRecordIn(BaseModel):
    kind: Annotated[str, Field(min_length=1, max_length=40, description="payload, sieve, or any other")]
    payload: dict[str, Any] = Field(default_factory=dict)
    recorded_at: datetime | None = None
    project: str | int | None = Field(
        None, description="Project name or id; default: the project_id query parameter"
    )
    image: str | int | None = Field(None, description="Photo file name or id within the project")


class SensorRecordsIn(BaseModel):
    records: Annotated[list[SensorRecordIn], Field(min_length=1, max_length=10000)]


class SensorRecordOut(_Out):
    id: int
    project_id: int | None
    image_id: int | None
    image: str | None = Field(None, description="File name of the photo the record belongs to")
    source: str
    kind: str
    kind_label: str
    recorded_at: datetime | None
    payload: dict[str, Any]
    created_at: datetime


class ImportedRecord(BaseModel):
    line: int | None
    where: str
    project_id: int
    project: str
    kind: str
    image_id: int | None
    note: str


class SkippedRecord(BaseModel):
    line: int | None
    where: str
    reason: str


class ImportOut(BaseModel):
    adapter: str
    records: int
    applied: list[ImportedRecord]
    skipped: list[SkippedRecord]


# --- trends ---------------------------------------------------------------------------------
class TrendRow(BaseModel):
    project_id: int
    name: str
    location: str
    dated_at: datetime | None
    created_at: datetime
    n_photos: int
    p50: float | None
    p80: float | None
    p50_source: str | None
    p80_source: str | None
    mean: float | None
    fines: float | None
    problem: str | None = Field(None, description="Why the project has no results, when it has photos")


class TrendsOut(BaseModel):
    projects: list[TrendRow]


# --- registries & settings ------------------------------------------------------------------
class EngineOut(BaseModel):
    name: str
    label: str
    description: str
    available: bool
    unavailable_reason: str
    default_params: dict[str, Any]
    custom: bool = Field(
        False, description="A trained model from models/custom (engine name custom:<folder>)"
    )
    photo_type: str = Field(
        "", description="Kind of photo a trained model was made for: handheld, bucket, ..."
    )
    details: dict[str, Any] = Field(
        default_factory=dict,
        description="Trained models: folder, base engine, weights file, SHA-256, training record",
    )


class ModelParamOut(BaseModel):
    name: str
    label: str
    unit: str
    is_size: bool
    description: str


class DistributionModelOut(BaseModel):
    key: str
    name: str
    formula: str
    params: list[ModelParamOut]
    default_fixed: dict[str, float]
    fit_upper_quantile: float | None
    references: list[str]


class SettingsOut(BaseModel):
    effective: dict[str, Any] = Field(description="Built-in defaults merged with the site file")
    site_file: dict[str, Any] = Field(description="Overrides stored in config/defaults.toml")
    json_schema: dict[str, Any]


class VersionOut(BaseModel):
    version: str
    engines: list[str]
    database: str
