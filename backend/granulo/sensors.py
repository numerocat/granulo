"""Data from other systems: EXIF, CSV tables and JSON records, stored per project or photo."""

from __future__ import annotations

import csv
import io
import json
import math
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import PurePath
from typing import Any

from sqlmodel import Session, col, func, select

from .db import Image, Project, SensorRecord
from .imaging import load_image

KINDS: dict[str, str] = {
    "photo": "Photo EXIF",
    "payload": "Payload",
    "sieve": "Sieve results",
}


class SensorDataError(ValueError):
    """A file or record that cannot be read; the message says what to fix."""


@dataclass
class ParsedRecord:
    kind: str
    payload: dict[str, Any]
    recorded_at: datetime | None = None
    project: str | int | None = None  # project name or id, when the source names it
    image: str | int | None = None  # photo file name or id, when the source names it
    line: int | None = None  # row or item number in the source, for messages
    notes: list[str] = field(default_factory=list)


class Adapter(ABC):
    name: str = ""
    label: str = ""
    description: str = ""
    extensions: tuple[str, ...] = ()  # files this adapter imports; empty for automatic sources
    kinds: tuple[str, ...] = ()

    @abstractmethod
    def parse(self, data: bytes, filename: str) -> list[ParsedRecord]: ...

    def describe(self) -> dict:
        return {
            "name": self.name,
            "label": self.label,
            "description": self.description,
            "extensions": list(self.extensions),
            "kinds": list(self.kinds),
        }


REGISTRY: dict[str, Adapter] = {}


def register(cls: type[Adapter]) -> type[Adapter]:
    REGISTRY[cls.name] = cls()
    return cls


def adapters() -> list[Adapter]:

    return list(REGISTRY.values())


def adapter_for(filename: str) -> Adapter | None:
    ext = PurePath(filename).suffix.lower()
    return next((a for a in adapters() if ext and ext in a.extensions), None)


def parse_time(value: Any) -> datetime | None:
    """ISO 8601 or a few common spreadsheet forms (2026-12-07 14:30, 07/12/2026); None when empty."""
    if value in (None, ""):
        return None
    if isinstance(value, datetime):
        return value
    text = str(value).strip()
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d %H:%M", "%d/%m/%Y %H:%M", "%d/%m/%Y", "%Y/%m/%d", "%d-%m-%Y"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    raise SensorDataError(f"'{text}' is not a date (use 2026-12-07 or 2026-12-07T14:30).")


@register
class ExifAdapter(Adapter):
    name = "exif"
    label = "Photo EXIF"
    description = (
        "Camera, lens focal length, time taken and GPS position, read from each photo when it is uploaded."
    )
    extensions = ()
    kinds = ("photo",)

    def parse(self, data: bytes, filename: str) -> list[ParsedRecord]:
        exif = load_image(data).exif
        if not exif:
            return []
        return [ParsedRecord("photo", exif, recorded_at=parse_time(exif.get("taken_at")), image=filename)]


def records_from(items: Any) -> list[ParsedRecord]:
    if isinstance(items, dict):
        items = items.get("records")
    if not isinstance(items, list):
        raise SensorDataError('Send a list of records, or {"records": [...]}.')
    out = []
    for i, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise SensorDataError(f"Record {i} is not an object.")
        kind = item.get("kind")
        if not isinstance(kind, str) or not kind.strip() or len(kind) > 40:
            raise SensorDataError(f"Record {i} needs a 'kind' (for example payload or sieve).")
        payload = item.get("payload", {})
        if not isinstance(payload, dict):
            raise SensorDataError(f"Record {i}: 'payload' must be an object.")
        try:
            when = parse_time(item.get("recorded_at"))
        except SensorDataError as exc:
            raise SensorDataError(f"Record {i}: {exc}") from exc
        out.append(
            ParsedRecord(
                kind.strip(),
                payload,
                when,
                project=item.get("project", item.get("project_id")),
                image=item.get("image", item.get("image_id")),
                line=i,
            )
        )
    return out


@register
class JsonAdapter(Adapter):
    name = "json"
    label = "JSON records"
    description = "Records from other systems: payload tonnes, sieving results or any other data."
    extensions = (".json",)
    kinds = ("payload", "sieve", "any other")

    def parse(self, data: bytes, filename: str) -> list[ParsedRecord]:
        try:
            return records_from(json.loads(data.decode("utf-8-sig")))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SensorDataError(f"The file is not valid JSON ({exc}).") from exc


PROJECT_COLUMNS = {"project", "project_name", "project_id", "name"}
DATE_COLUMNS = {"date", "time", "recorded_at", "timestamp"}
PHOTO_COLUMNS = {"photo", "image", "file", "filename", "photo_name"}
TONNES_COLUMNS = {"tonnes", "tons", "payload", "payload_t", "weight", "weight_t"}
SIZE_COLUMNS = {"size", "size_mm", "sieve", "sieve_mm", "aperture", "aperture_mm"}
PASSING_COLUMNS = {"passing", "passing_pct", "pct_passing", "percent_passing", "cumulative_passing"}


def normalise(header: str) -> str:
    h = re.sub(r"\(.*?\)|\[.*?\]", "", header.strip().lower())
    return re.sub(r"[^a-z0-9]+", "_", h).strip("_")


def unit_of(header: str) -> str:
    m = re.search(r"[(\[]\s*([^)\]]+?)\s*[)\]]", header)
    return m.group(1).strip().lower() if m else ""


def number(raw: str | None) -> float | None:
    if raw is None:
        return None
    text = raw.strip().replace("%", "").replace("\xa0", "").strip()
    if not text:
        return None
    if re.fullmatch(r"-?\d+,\d+", text):
        text = text.replace(",", ".")
    try:
        return float(text)
    except ValueError as exc:
        raise SensorDataError(f"'{raw}' is not a number.") from exc


def decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    raise SensorDataError("The file is not text (CSV).")


def _find(columns: dict[str, str], names: set[str]) -> str | None:
    return next((raw for raw, norm in columns.items() if norm in names), None)


@register
class CsvTableAdapter(Adapter):
    name = "csv"
    label = "CSV table"
    description = "Payload tonnes per photo, or a sieving result."
    extensions = (".csv", ".txt", ".tsv")
    kinds = ("payload", "sieve")

    def parse(self, data: bytes, filename: str) -> list[ParsedRecord]:
        text = decode(data)
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if len(lines) < 2:
            raise SensorDataError("The table needs a header row and at least one row of values.")
        try:
            dialect = csv.Sniffer().sniff(lines[0], delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        rows = list(csv.DictReader(io.StringIO("\n".join(lines)), dialect=dialect))
        columns = {raw: normalise(raw) for raw in (rows[0].keys() if rows else []) if raw}
        project_col = _find(columns, PROJECT_COLUMNS)
        date_col = _find(columns, DATE_COLUMNS)
        size_col, pass_col = _find(columns, SIZE_COLUMNS), _find(columns, PASSING_COLUMNS)
        photo_col, tonnes_col = _find(columns, PHOTO_COLUMNS), _find(columns, TONNES_COLUMNS)
        if size_col and pass_col:
            return self._sieve(rows, size_col, pass_col, project_col, date_col)
        if photo_col and tonnes_col:
            return self._payload(rows, photo_col, tonnes_col, project_col, date_col)
        raise SensorDataError(
            "No known columns. A payload table needs photo and tonnes; a sieve table needs size and passing."
        )

    @staticmethod
    def _cell(row: dict, col: str | None) -> str:
        return (row.get(col) or "").strip() if col else ""

    def _payload(self, rows, photo_col, tonnes_col, project_col, date_col) -> list[ParsedRecord]:
        out = []
        for i, row in enumerate(rows, start=2):
            photo = self._cell(row, photo_col)
            try:
                tonnes = number(self._cell(row, tonnes_col))
                when = parse_time(self._cell(row, date_col))
            except SensorDataError as exc:
                raise SensorDataError(f"Row {i}: {exc}") from exc
            if not photo or tonnes is None:
                continue
            out.append(
                ParsedRecord(
                    "payload",
                    {"tonnes": tonnes},
                    when,
                    project=self._cell(row, project_col) or None,
                    image=photo,
                    line=i,
                )
            )
        return out

    def _sieve(self, rows, size_col, pass_col, project_col, date_col) -> list[ParsedRecord]:
        unit = unit_of(size_col)
        factor = {"m": 1000.0, "cm": 10.0, "in": 25.4, "inch": 25.4, "inches": 25.4}.get(unit, 1.0)
        groups: dict[str, dict] = {}
        for i, row in enumerate(rows, start=2):
            try:
                size = number(self._cell(row, size_col))
                passing = number(self._cell(row, pass_col))
                when = parse_time(self._cell(row, date_col))
            except SensorDataError as exc:
                raise SensorDataError(f"Row {i}: {exc}") from exc
            if size is None or passing is None:
                continue
            g = groups.setdefault(
                self._cell(row, project_col), {"sizes": [], "passing": [], "when": when, "line": i}
            )
            g["sizes"].append(size * factor)
            g["passing"].append(passing)
        out = []
        for project, g in groups.items():
            out.append(
                ParsedRecord(
                    "sieve",
                    {"sizes_mm": g["sizes"], "passing_pct": g["passing"]},
                    g["when"],
                    project=project or None,
                    line=g["line"],
                )
            )
        return out


def find_project(session: Session, ref: Any, default: Project | None) -> tuple[Project | None, str]:
    if ref is None or (isinstance(ref, str) and not ref.strip()):
        if default is None:
            return None, "No project given: add a project column or field, or import from the project's page."
        return default, ""
    text = str(ref).strip()
    named = session.exec(select(Project).where(func.lower(Project.name) == text.lower())).all()
    if len(named) == 1:
        return named[0], ""
    if len(named) > 1:
        return None, f"More than one project is named '{text}': use the project id instead."
    if text.isdigit() and (b := session.get(Project, int(text))) is not None:
        return b, ""
    return None, f"No project named '{text}'."


def find_image(session: Session, project: Project, ref: Any) -> tuple[Image | None, str]:
    if ref is None or (isinstance(ref, str) and not ref.strip()):
        return None, ""
    text = str(ref).strip().lower()
    images = session.exec(select(Image).where(Image.project_id == project.id)).all()
    exact = [im for im in images if im.filename.lower() == text]
    stem = [im for im in images if im.filename.lower().rsplit(".", 1)[0] == text.rsplit(".", 1)[0]]
    by_id = [im for im in images if text.isdigit() and im.id == int(text)]
    for found in (exact, by_id, stem):
        if len(found) == 1:
            return found[0], ""
        if len(found) > 1:
            return None, f"Project {project.name} has more than one photo named '{ref}'."
    return None, f"Project {project.name} has no photo named '{ref}'."


def _numbers(values: Any, name: str) -> list[float]:
    if not isinstance(values, list) or not values:
        raise SensorDataError(f"'{name}' must be a list of numbers.")
    out = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v):
            raise SensorDataError(f"'{name}' must hold numbers only.")
        out.append(float(v))
    return out


def sieve_curve(payload: dict) -> tuple[list[float], list[float]]:
    """Sizes (mm, increasing) and % passing of a sieve record, checked."""
    sizes = _numbers(payload.get("sizes_mm"), "sizes_mm")
    passing = _numbers(payload.get("passing_pct"), "passing_pct")
    if len(sizes) != len(passing):
        raise SensorDataError("'sizes_mm' and 'passing_pct' need the same number of values.")
    if len(sizes) < 2:
        raise SensorDataError("A sieve result needs at least two sizes.")
    if min(sizes) <= 0 or len(set(sizes)) != len(sizes):
        raise SensorDataError("Sieve sizes must be positive and different.")
    if min(passing) < 0 or max(passing) > 100:
        raise SensorDataError("Percent passing must be between 0 and 100.")
    pairs = sorted(zip(sizes, passing, strict=True))
    if any(b[1] < a[1] - 0.5 for a, b in zip(pairs, pairs[1:], strict=False)):
        raise SensorDataError("Percent passing must not drop as the size grows (cumulative passing).")
    return [p[0] for p in pairs], [p[1] for p in pairs]


def _apply(session: Session, rec: ParsedRecord, project: Project, image: Image | None) -> tuple[dict, str]:
    """Check and apply one record; returns the payload to store and a note of what changed."""
    payload = dict(rec.payload)
    if rec.kind == "payload":
        t = payload.get("tonnes")
        if isinstance(t, bool) or not isinstance(t, int | float) or not 0 < t < 1e6:
            raise SensorDataError("'tonnes' must be a positive number.")
        if image is None:
            raise SensorDataError("A payload record needs the photo it belongs to.")
        image.weight = float(t)
        session.add(image)
        return payload, f"Weight of {image.filename} set to {t:g} t"
    if rec.kind == "sieve":
        sizes, passing = sieve_curve(payload)
        return {**payload, "sizes_mm": sizes, "passing_pct": passing}, f"Sieve result with {len(sizes)} sizes"
    return payload, "Stored"


def import_records(
    session: Session, records: list[ParsedRecord], source: str, default: Project | None
) -> dict:
    """Store and apply records; one transaction for the whole import."""
    unit = "Row" if source == "csv" else "Record"
    applied: list[dict] = []
    skipped: list[dict] = []
    for i, rec in enumerate(records, start=1):
        line = rec.line if rec.line is not None else i
        where = f"{unit} {line}"
        project, why = find_project(session, rec.project, default)
        image = None
        if project is not None:
            image, why = find_image(session, project, rec.image)
        if project is None or why:
            skipped.append({"line": line, "where": where, "reason": why})
            continue
        try:
            payload, note = _apply(session, rec, project, image)
        except SensorDataError as exc:
            skipped.append({"line": line, "where": where, "reason": str(exc)})
            continue
        session.add(
            SensorRecord(
                project_id=project.id,
                image_id=image.id if image else None,
                source=source,
                kind=rec.kind,
                recorded_at=rec.recorded_at,
                payload=payload,
            )
        )
        applied.append(
            {
                "line": line,
                "where": where,
                "project_id": project.id,
                "project": project.name,
                "kind": rec.kind,
                "image_id": image.id if image else None,
                "note": note,
            }
        )
    session.commit()
    return {"records": len(records), "applied": applied, "skipped": skipped}


def record_out(session: Session, r: SensorRecord) -> dict:
    image = session.get(Image, r.image_id) if r.image_id else None
    return {
        **r.model_dump(),
        "image": image.filename if image else None,
        "kind_label": KINDS.get(r.kind, r.kind.replace("_", " ").capitalize()),
    }


def list_records(session: Session, project_id: int, kind: str | None = None) -> list[dict]:
    stmt = select(SensorRecord).where(SensorRecord.project_id == project_id)
    if kind:
        stmt = stmt.where(SensorRecord.kind == kind)
    stmt = stmt.order_by(col(SensorRecord.recorded_at).desc().nulls_last(), col(SensorRecord.id).desc())
    return [record_out(session, r) for r in session.exec(stmt).all()]


def sieve_references(session: Session, project_id: int) -> list[dict]:
    """Sieving results of a project, in metres and fractions, for the grading chart."""
    out = []
    rows = session.exec(
        select(SensorRecord)
        .where(SensorRecord.project_id == project_id, SensorRecord.kind == "sieve")
        .order_by(col(SensorRecord.id))
    ).all()
    for r in rows:
        try:
            sizes, passing = sieve_curve(r.payload)
        except SensorDataError:
            continue
        x = [s / 1000.0 for s in sizes]
        f = [p / 100.0 for p in passing]
        when = r.recorded_at.date().isoformat() if r.recorded_at else ""
        out.append(
            {
                "id": r.id,
                "label": r.payload.get("label") or ("Sieving " + when).strip(),
                "source": r.source,
                "recorded_at": r.recorded_at,
                "sizes": x,
                "passing": f,
                "p50": size_at_passing(x, f, 0.5),
                "p80": size_at_passing(x, f, 0.8),
            }
        )
    return out


def size_at_passing(sizes: list[float], passing: list[float], q: float) -> float | None:
    """Size at fraction ``q`` passing, interpolated linearly in log size; None outside the sieved range."""
    for (x0, f0), (x1, f1) in zip(
        zip(sizes, passing, strict=True), zip(sizes[1:], passing[1:], strict=True), strict=False
    ):
        if f0 <= q <= f1 and f1 > f0:
            t = (q - f0) / (f1 - f0)
            return float(math.exp(math.log(x0) + t * (math.log(x1) - math.log(x0))))
    return None
