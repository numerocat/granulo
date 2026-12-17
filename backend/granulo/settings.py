"""Folders, and the analysis settings (built-in defaults, site file, project and analysis overrides)."""

from __future__ import annotations

import hashlib
import json
import os
import tomllib
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

_PKG = Path(__file__).resolve().parent
# repo root = backend/granulo/../..
ROOT = Path(os.environ.get("GRANULO_HOME", _PKG.parent.parent)).resolve()
DATA_DIR = Path(os.environ.get("GRANULO_DATA", ROOT / "data")).resolve()
MODELS_DIR = ROOT / "models"
BUILTIN_MODELS_DIR = MODELS_DIR / "builtin"
CUSTOM_MODELS_DIR = MODELS_DIR / "custom"
CONFIG_DIR = ROOT / "config"
FRONTEND_DIST = ROOT / "frontend" / "dist"

HF_CACHE = BUILTIN_MODELS_DIR / "hf"
CELLPOSE_CACHE = BUILTIN_MODELS_DIR / "cellpose"

# Model caches live inside the project so the install is self-contained.
os.environ.setdefault("CELLPOSE_LOCAL_MODELS_PATH", str(CELLPOSE_CACHE))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def ensure_dirs() -> None:
    for d in (DATA_DIR, BUILTIN_MODELS_DIR, CUSTOM_MODELS_DIR, HF_CACHE, CELLPOSE_CACHE, CONFIG_DIR):
        d.mkdir(parents=True, exist_ok=True)


DEFAULTS_FILE = CONFIG_DIR / "defaults.toml"


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ScaleSettings(_M):
    kind: Literal["sphere", "line", "aruco"] = Field("sphere", description="Default scale reference")
    sphere_diameter_m: Annotated[float, Field(gt=0, le=5)] = 0.25
    sphere_color: Literal["magenta", "blue", "orange", "red", "yellow", "green"] = "magenta"
    line_length_m: Annotated[float, Field(gt=0, le=100)] = 1.0
    aruco_marker_m: Annotated[float, Field(gt=0, le=5)] = 0.15
    aruco_dictionary: str = "DICT_5X5_100"
    model: Literal["auto", "constant", "rows", "affine"] = Field(
        "auto", description="Scale-field model: auto picks from the number of references"
    )
    use_default: bool = Field(
        True, description="Use the default scale below for a photo in which no scale object is found"
    )
    # 14.48 m and 2.41 m: 100 px/m along the top row of a 1448 px wide photo, rising to 600 px/m along its bottom row
    default_top_width_m: Annotated[float, Field(gt=0, le=1000)] = Field(
        14.48, description="Default scale: width of the scene along the top edge of the photo (m)"
    )
    default_bottom_width_m: Annotated[float, Field(gt=0, le=1000)] = Field(
        2.41, description="Default scale: width of the scene along the bottom edge of the photo (m)"
    )


class SegmentationSettings(_M):
    engine: str = Field(
        "hybrid",
        description="Segmentation engine: hybrid, classical, sam2-auto, cellpose, or custom:<name> for a trained model",
    )
    params: dict[str, Any] = Field(default_factory=dict, description="Engine parameter overrides")
    max_side: Annotated[int, Field(ge=512, le=8192)] = 2048
    min_fragment_px: Annotated[float, Field(ge=4, le=100)] = Field(
        12.0, description="N_min: smallest resolvable fragment minor axis, working pixels"
    )


class AreaSettings(_M):
    far_field_ratio: Annotated[float | None, Field(ge=1.5)] = Field(
        6.0, description="Exclude rows whose scale is less than 1/ratio of the nearest part (None = off)"
    )


class PsdSettings(_M):
    size_metric: Literal["minor", "ecd", "feret_min", "feret_max", "major"] = "minor"
    weighting: Literal["area", "volume"] = "area"
    fines: Literal["local_delesse", "resolved", "model", "manual"] = "local_delesse"
    manual_fines: Annotated[float | None, Field(ge=0, lt=1)] = None
    w_max: Annotated[float, Field(ge=1, le=20)] = 4.0
    min_cells: Annotated[float, Field(ge=10)] = 100.0


BEST_FIT = "best"


class FitSettings(_M):
    models: list[str] = Field(default_factory=lambda: ["swebrec", "rosin_rammler", "kuz_ram", "ggs", "tcm"])
    primary_model: str = Field(
        BEST_FIT,
        description="Model that gives sizes outside the measured range; 'best' = the best-fitting one",
    )
    method: Literal["lsq", "mle"] = "lsq"
    fixed: dict[str, dict[str, float]] = Field(
        default_factory=dict, description="Per-model fixed parameters, e.g. {'tcm': {'c': 0.002, 'd': 0.8}}"
    )


class ReportSettings(_M):
    fines_m: Annotated[float, Field(gt=0)] = 0.025
    units: Literal["mm", "in"] = "mm"


class MergeSettings(_M):
    mode: Literal["pooled", "equal", "weighted"] = "pooled"
    weight_sensor: str | None = Field(None, description="Sensor field used as photo weight (mode 'weighted')")
    n_boot: Annotated[int, Field(ge=0, le=5000)] = 400
    level: Annotated[float, Field(gt=0.5, lt=1)] = 0.90


class Settings(_M):
    scale: ScaleSettings = Field(default_factory=ScaleSettings)
    segmentation: SegmentationSettings = Field(default_factory=SegmentationSettings)
    area: AreaSettings = Field(default_factory=AreaSettings)
    psd: PsdSettings = Field(default_factory=PsdSettings)
    fit: FitSettings = Field(default_factory=FitSettings)
    report: ReportSettings = Field(default_factory=ReportSettings)
    merge: MergeSettings = Field(default_factory=MergeSettings)

    def segmentation_hash(self) -> str:
        """Hash of everything that changes the label map (cache key with image + scale + ROI)."""
        return canonical_hash(self.segmentation.model_dump())

    def full_hash(self) -> str:
        return canonical_hash(self.model_dump())


def canonical_hash(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def deep_merge(base: dict, over: dict | None) -> dict:
    out = dict(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k not in ("params", "fixed"):
            out[k] = deep_merge(out[k], v)
        elif isinstance(v, dict) and isinstance(out.get(k), dict):
            merged = dict(out[k])
            merged.update(v)
            out[k] = merged
        else:
            out[k] = v
    return out


def site_defaults() -> dict:
    if DEFAULTS_FILE.exists():
        with DEFAULTS_FILE.open("rb") as f:
            return tomllib.load(f)
    return {}


def effective_settings(*layers: dict | None) -> Settings:
    """Built-in defaults, then the site file, then each override layer in order."""
    data = deep_merge(Settings().model_dump(), site_defaults())
    for layer in layers:
        data = deep_merge(data, layer)
    return Settings.model_validate(data)
