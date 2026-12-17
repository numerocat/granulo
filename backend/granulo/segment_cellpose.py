"""Cellpose-SAM engine, and trained models from models/custom run as engines (custom:<name>)."""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import threading
from datetime import date
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .segment import (
    VOID,
    Engine,
    EngineError,
    ProgressFn,
    SegmentationResult,
    Timer,
    _noop,
    builtin_engine,
    file_key,
    file_sha256,
    fill_fragment_holes,
    register,
    relabel_sequential,
    remove_small,
)
from .segment_sam import void_from_gaps
from .settings import CELLPOSE_CACHE, CUSTOM_MODELS_DIR
from .storage import atomic_write

_LOCK = threading.Lock()
_MODELS: dict[str, object] = {}


def weights_file(model: str) -> Path:
    """The weights of a built-in model name (cpsam, cpsam_v2) or of a model given by its path."""
    p = Path(model)
    return p if p.exists() else CELLPOSE_CACHE / model


def _load(model: str):
    with _LOCK:
        if model not in _MODELS:
            from cellpose import models

            pm = model if not Path(model).exists() else str(Path(model).resolve())
            # float32: Cellpose's default bfloat16 is emulated on most CPUs and was over 10x slower here
            _MODELS[model] = models.CellposeModel(gpu=False, pretrained_model=pm, use_bfloat16=False)
        return _MODELS[model]


@register
class CellposeEngine(Engine):
    name = "cellpose"
    label = "Cellpose-SAM"
    description = (
        "Cellpose-SAM, built-in or fine-tuned with the training kit. "
        "About 4x slower than the hybrid on a CPU."
    )
    default_params = {
        "model": "cpsam_v2",  # built-in name or path to a fine-tuned model
        "diameter": None,  # px; None lets Cellpose-SAM work at native scale
        "zoom": 1.0,  # resample the image before inference (2 = rocks twice as large)
        "flow_threshold": 0.4,
        "cellprob_threshold": 0.0,
        "batch_size": 8,
        "min_fragment_px": 12,
        "gap_width_m": 0.06,
        "void_otsu": True,  # void rule of the classical engine, see there
    }

    model_param = "model"
    revision = 2  # 2: float32 weights (bfloat16 before), so earlier detections are not reused

    def available(self):
        if importlib.util.find_spec("cellpose") is None:
            return False, "Cellpose is not installed (uv sync --extra cellpose)"
        return True, ""

    def model_key(self, params: dict) -> str:
        model = str(params.get("model") or self.default_params["model"])
        return f"{model}:{file_key(weights_file(model))}"

    def model_sha(self, params: dict) -> str:
        w = weights_file(str(params.get("model") or self.default_params["model"]))
        return file_sha256(w) if w.is_file() else ""

    def segment(self, rgb, roi_mask, k_map, params=None, progress: ProgressFn | None = None):
        p = self.params(params)
        progress = progress or _noop
        timer = Timer()
        roi = roi_mask.astype(bool)
        model = _load(str(p["model"]))
        timer.mark("load")
        h, w = rgb.shape[:2]
        z = float(p["zoom"] or 1.0)
        img = (
            rgb if z == 1.0 else cv2.resize(rgb, (round(w * z), round(h * z)), interpolation=cv2.INTER_CUBIC)
        )
        masks, _flows, _styles = model.eval(
            img,
            batch_size=int(p["batch_size"]),
            diameter=p["diameter"],
            flow_threshold=p["flow_threshold"],
            cellprob_threshold=p["cellprob_threshold"],
            min_size=int(p["min_fragment_px"] ** 2 / 2),
        )
        if z != 1.0:
            masks = cv2.resize(masks.astype(np.int32), (w, h), interpolation=cv2.INTER_NEAREST)
        timer.mark("cellpose")
        progress(0.85, "Cellpose finished")
        labels = masks.astype(np.uint32)
        _gap, void, strength = void_from_gaps(rgb, roi, k_map, p)
        labels = fill_fragment_holes(labels)
        labels, removed = remove_small(labels, p["min_fragment_px"])
        labels[void & (labels == 0)] = VOID
        labels[~roi] = 0
        labels = relabel_sequential(labels)
        timer.mark("cleanup")
        progress(1.0, "Done")
        return SegmentationResult(
            labels=labels,
            engine=self.name,
            params=p,
            timings=timer.total(),
            meta={"model": str(p["model"]), "removed_small": removed},
            gap_strength=strength.astype(np.float32),
        )


PREFIX = "custom:"
CARD_FILE = "model.json"
NAME_RE = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
ROOT: Path = CUSTOM_MODELS_DIR  # read at call time, so tests can point it elsewhere


class ModelCard(BaseModel):
    model_config = ConfigDict(extra="allow")

    label: str = Field(min_length=1, max_length=80)
    engine: str = "cellpose"
    weights: str = Field(min_length=1, max_length=200)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    description: str = ""
    photo_type: str = ""
    created: str = ""
    params: dict[str, Any] = Field(default_factory=dict)
    training: dict[str, Any] = Field(default_factory=dict)

    @field_validator("weights")
    @classmethod
    def _inside_folder(cls, v: str) -> str:
        if Path(v).name != v or v in {".", ".."}:
            raise ValueError("must be the name of a file in the model's folder")
        return v


def _runner(engine: str) -> Engine | None:
    """The built-in engine that runs trained weights of this kind, if any."""
    base = builtin_engine(engine)
    return base if base is not None and base.model_param else None


def weight_engines() -> list[str]:
    from .segment import _REGISTRY

    builtin_engine("")  # make sure the registry is populated
    return [name for name, e in _REGISTRY.items() if e.model_param]


class CustomModelEngine(Engine):
    """A trained model, run by the built-in engine its card names."""

    def __init__(self, folder: Path, card: ModelCard | None, problem: str = ""):
        self.folder = folder
        self.card = card
        self.problem = problem
        self.name = PREFIX + folder.name
        self.label = card.label if card else folder.name
        base = _runner(card.engine) if card else None
        self.default_params = {**base.default_params, **card.params} if base and card else {}
        if card is None:
            self.description = "A trained model whose model.json cannot be used."
        else:
            runs_on = base.label if base else card.engine
            text = card.description or f"Trained model, run by {runs_on}."
            self.description = f"{text} Trained on {card.photo_type} photos." if card.photo_type else text

    @property
    def weights_path(self) -> Path:
        assert self.card is not None
        return self.folder / self.card.weights

    def available(self) -> tuple[bool, str]:
        if self.card is None:
            return False, self.problem
        base = builtin_engine(self.card.engine)
        if base is None:
            return (
                False,
                f"model.json names the engine '{self.card.engine}', which this version of the app does not have",
            )
        if not base.model_param:
            return False, f"The {base.label} engine cannot run trained weights"
        ok, why = base.available()
        if not ok:
            return False, why
        if not self.weights_path.exists():
            return (
                False,
                f"The weights file '{self.card.weights}' is missing from models/custom/{self.folder.name}",
            )
        return True, ""

    def params(self, overrides: dict | None = None) -> dict:
        p = super().params(overrides)
        base = _runner(self.card.engine) if self.card else None
        if base is not None:
            p[base.model_param] = str(self.weights_path)  # the card decides which weights run
        return p

    def verify(self) -> None:
        """Raise EngineError unless the model can run and its weights are the ones the card describes."""
        ok, why = self.available()
        if not ok:
            raise EngineError(f"The model '{self.label}' cannot run: {why}.")
        assert self.card is not None
        actual = file_sha256(self.weights_path) if self.weights_path.is_file() else ""
        if actual != self.card.sha256:
            raise EngineError(
                f"The weights of the model '{self.label}' are not the ones its model.json describes "
                f"(SHA-256 {actual[:12] or 'missing'}, expected {self.card.sha256[:12]}). Register the model again."
            )

    def segment(
        self,
        rgb,
        roi_mask,
        k_map,
        params: dict | None = None,
        progress: ProgressFn | None = None,
    ) -> SegmentationResult:
        self.verify()
        assert self.card is not None
        base = _runner(self.card.engine)
        assert base is not None
        res = base.segment(rgb, roi_mask, k_map, self.params(params), progress)
        res.engine = self.name
        res.meta = {**res.meta, "model": self.folder.name, "runs_on": base.name}
        res.model_sha = self.card.sha256
        return res

    @property
    def revision(self) -> int:  # type: ignore[override]  (follows the engine that runs the weights)
        base = _runner(self.card.engine) if self.card else None
        return base.revision if base is not None else 0

    def model_key(self, params: dict) -> str:
        return self.card.sha256 if self.card else ""

    def model_sha(self, params: dict) -> str:
        return self.card.sha256 if self.card else ""

    def describe(self) -> dict:
        d = super().describe()
        details: dict[str, Any] = {"folder": f"models/custom/{self.folder.name}"}
        if self.card is not None:
            details.update(
                runs_on=self.card.engine,
                weights=self.card.weights,
                sha256=self.card.sha256,
                created=self.card.created,
                training=self.card.training,
            )
        d.update(custom=True, photo_type=self.card.photo_type if self.card else "", details=details)
        return d


def _first_error(exc: ValidationError) -> str:
    e = exc.errors()[0]
    where = ".".join(str(x) for x in e.get("loc", ()))
    return f"{where}: {e['msg']}" if where else e["msg"]


def _read(folder: Path) -> CustomModelEngine:
    try:
        card = ModelCard.model_validate_json((folder / CARD_FILE).read_bytes())
    except ValidationError as exc:
        return CustomModelEngine(folder, None, f"model.json is not valid ({_first_error(exc)})")
    except OSError as exc:
        return CustomModelEngine(folder, None, f"model.json cannot be read ({exc.strerror or exc})")
    return CustomModelEngine(folder, card)


def discover() -> list[CustomModelEngine]:
    """Every model folder under models/custom that has a model.json, usable or not, by name."""
    if not ROOT.is_dir():
        return []
    return [
        _read(f)
        for f in sorted(ROOT.iterdir(), key=lambda p: p.name)
        if f.is_dir() and (f / CARD_FILE).is_file()
    ]


def find(name: str) -> CustomModelEngine | None:
    folder = ROOT / name.removeprefix(PREFIX)
    if not name.startswith(PREFIX) or folder.parent != ROOT or not (folder / CARD_FILE).is_file():
        return None
    return _read(folder)


def register_model(
    weights: Path,
    name: str,
    label: str,
    *,
    engine: str = "cellpose",
    description: str = "",
    photo_type: str = "",
    params: dict[str, Any] | None = None,
    training: dict[str, Any] | None = None,
    replace: bool = False,
) -> CustomModelEngine:
    """Copy trained weights into models/custom/<name>/ and write their model.json card."""
    if not NAME_RE.fullmatch(name):
        raise ValueError(
            "A model name uses lower-case letters, digits, '.', '_' and '-', starts with a letter or digit "
            "and has at most 64 characters."
        )
    src = Path(weights)
    if not src.is_file():
        raise FileNotFoundError(f"There is no weights file at {src}.")
    if _runner(engine) is None:
        raise ValueError(f"Trained weights can run on these engines: {', '.join(weight_engines())}.")
    folder = ROOT / name
    card_path = folder / CARD_FILE
    old: ModelCard | None = None
    if card_path.exists():
        if not replace:
            raise FileExistsError(
                f"A model named '{name}' already exists. Replace it, or choose another name."
            )
        try:
            old = ModelCard.model_validate_json(card_path.read_bytes())
        except (ValidationError, OSError):
            old = None
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / src.name
    if src.resolve() != dest.resolve():
        part = dest.with_name(dest.name + ".part")
        shutil.copyfile(src, part)
        os.replace(part, dest)
    card = ModelCard(
        label=label,
        engine=engine,
        weights=dest.name,
        sha256=file_sha256(dest),
        description=description,
        photo_type=photo_type,
        created=date.today().isoformat(),
        params=dict(params or {}),
        training=dict(training or {}),
    )
    atomic_write(card_path, (card.model_dump_json(indent=2) + "\n").encode("utf-8"))
    if old is not None and old.weights != dest.name:
        (folder / old.weights).unlink(missing_ok=True)
    return CustomModelEngine(folder, card)
