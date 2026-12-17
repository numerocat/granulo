"""Background worker: runs queued detections one at a time."""

from __future__ import annotations

import logging
import os
import threading
import time
from datetime import timedelta

import numpy as np
import psutil
from sqlalchemy import select as sa_select
from sqlalchemy import update
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError
from sqlmodel import Session, select

from .db import Analysis, Image, Job, init_db, utcnow
from .imaging import RoiSpec, load_image
from .pipeline import PipelineError, prepare, segment
from .scale import ScaleRef
from .services import measure_and_store
from .settings import DATA_DIR, Settings
from .storage import Storage

log = logging.getLogger("granulo.worker")

HEARTBEAT_S = 10.0
STALE_AFTER_S = 120.0
MAX_ATTEMPTS = 3


class JobCancelled(Exception):
    pass


# --- queue -----------------------------------------------------------------------
def claim_next(eng: Engine, pid: int | None = None) -> int | None:
    now = utcnow()
    first = sa_select(Job.id).where(Job.status == "queued").order_by(Job.id).limit(1).scalar_subquery()
    stmt = (
        update(Job)
        .where(Job.id == first, Job.status == "queued")
        .values(
            status="running",
            worker_pid=pid or os.getpid(),
            started_at=now,
            heartbeat_at=now,
            updated_at=now,
            attempts=Job.attempts + 1,
            progress=0.0,
            message="Starting",
        )
        .returning(Job.id)
    )
    with eng.begin() as conn:
        return conn.execute(stmt).scalar_one_or_none()


def requeue_stale(
    eng: Engine, *, stale_after_s: float = STALE_AFTER_S, max_attempts: int = MAX_ATTEMPTS
) -> int:
    """Requeue running jobs whose worker died (no heartbeat, or its process is gone)."""
    cutoff = utcnow() - timedelta(seconds=stale_after_s)
    me = os.getpid()
    n = 0
    with Session(eng) as s:
        for j in s.exec(select(Job).where(Job.status == "running")).all():
            stale = j.heartbeat_at is None or j.heartbeat_at < cutoff
            dead = j.worker_pid not in (None, me) and not psutil.pid_exists(j.worker_pid)
            if not (stale or dead):
                continue
            a = s.get(Analysis, j.analysis_id)
            now = utcnow()
            if j.attempts >= max_attempts:
                j.status = "failed"
                j.error = (
                    "The analysis stopped unexpectedly several times (the computer may be short of memory)."
                )
                j.finished_at = now
                if a is not None:
                    a.status, a.error, a.finished_at = "failed", j.error, now
            else:
                j.status = "queued"
                j.worker_pid = None
                j.message = "Requeued: the worker stopped while running it"
                if a is not None:
                    a.status = "queued"
            j.updated_at = now
            s.add(j)
            if a is not None:
                s.add(a)
            n += 1
        s.commit()
    return n


class Reporter:
    """Engine progress callback: throttled progress writes; raises :class:`JobCancelled` on request."""

    def __init__(self, eng: Engine, job_id: int, min_interval: float = 0.5) -> None:
        self.eng, self.job_id, self.min_interval = eng, job_id, min_interval
        self.lo, self.hi = 0.0, 1.0
        self._last = -1e9

    def phase(self, lo: float, hi: float, message: str) -> None:
        self.lo, self.hi = lo, hi
        self(0.0, message, force=True)

    def __call__(self, frac: float, message: str = "", force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last < self.min_interval:
            return
        self._last = now
        with Session(self.eng) as s:
            j = s.get(Job, self.job_id)
            if j is None or j.cancel_requested:
                raise JobCancelled()
            j.progress = float(self.lo + (self.hi - self.lo) * min(max(float(frac), 0.0), 1.0))
            if message:
                j.message = message
            j.heartbeat_at = j.updated_at = utcnow()
            s.add(j)
            s.commit()


class Heartbeat(threading.Thread):
    def __init__(self, eng: Engine, job_id: int, every: float = HEARTBEAT_S) -> None:
        super().__init__(daemon=True, name=f"heartbeat-{job_id}")
        self.eng, self.job_id, self.every = eng, job_id, every
        self._halt = threading.Event()

    def run(self) -> None:
        while not self._halt.wait(self.every):
            try:
                with self.eng.begin() as conn:
                    conn.execute(update(Job).where(Job.id == self.job_id).values(heartbeat_at=utcnow()))
            except Exception:  # noqa: BLE001  (a missed beat is harmless; the next one retries)
                log.warning("heartbeat for job %s failed", self.job_id, exc_info=True)

    def stop(self) -> None:
        self._halt.set()
        self.join(timeout=5)


# --- execution ---------------------------------------------------------------------
def _cached_labels(
    eng: Engine, storage: Storage, analysis_id: int, seg_key: str
) -> tuple[np.ndarray, int, str] | None:
    """Labels of an earlier detection with the same inputs: (labels, its analysis id, its model SHA-256)."""
    if not seg_key:
        return None
    with Session(eng) as s:
        rows = s.exec(
            select(Analysis.id, Analysis.model_sha)
            .where(Analysis.seg_key == seg_key, Analysis.status == "done", Analysis.id != analysis_id)
            .order_by(Analysis.id.desc())
        ).all()
    for aid, sha in rows:
        try:
            return storage.load_labels(aid)[0], aid, sha
        except (FileNotFoundError, OSError, KeyError):
            continue
    return None


def _run(eng: Engine, storage: Storage, snap: dict, rep: Reporter) -> dict:
    t_run = time.perf_counter()
    st = Settings.model_validate(snap["settings"])
    rep.phase(0.0, 0.04, "Loading the photo")
    img = load_image(storage.original(snap["sha"], snap["mime"]))
    refs = [ScaleRef.from_dict(r) for r in snap["inputs"].get("refs", [])]
    roi_spec = RoiSpec.from_dict(snap["inputs"].get("roi"))
    rep.phase(0.04, 0.08, "Scale and analysis area")
    prep = prepare(img.rgb, refs, roi_spec, st, scale_model=st.scale.model)

    timings: dict = {}
    meta: dict = {}
    model_sha: str | None = (
        None  # None: keep the one queued with the analysis (re-measures copy the parent's)
    )
    if snap["kind"] == "segment":
        cached = _cached_labels(eng, storage, snap["analysis_id"], snap["seg_key"])
        if cached is not None:
            labels, src, model_sha = cached
            meta = {"cached_from": src}
            rep.phase(0.08, 0.85, "Reusing an identical earlier detection")
        else:
            rep.phase(0.08, 0.85, f"Detecting fragments ({st.segmentation.engine})")
            seg = segment(prep, st, rep)
            labels, timings, meta, model_sha = seg.labels, seg.timings, seg.meta, seg.model_sha
    else:
        parent_labels, _ = storage.load_labels(snap["parent_id"])
        if parent_labels.shape != prep.roi.shape:
            raise PipelineError(
                "The working size of the photo changed since the detection: run a new detection."
            )
        labels = np.where(prep.roi, parent_labels, 0).astype(np.uint32)
        meta = {"labels_from": snap["parent_id"]}

    out = measure_and_store(
        storage,
        snap["analysis_id"],
        labels,
        prep,
        st,
        timings=timings,
        meta=meta,
        t_run=t_run,
        phase=rep.phase,
    )
    if model_sha is not None:
        out["model_sha"] = model_sha
    return out


def _finish(eng: Engine, job_id: int, status: str, *, message: str = "", error: str = "") -> None:
    with Session(eng) as s:
        j = s.get(Job, job_id)
        if j is None:
            return
        now = utcnow()
        j.status, j.error, j.finished_at, j.updated_at = status, error, now, now
        j.message = message or {"failed": "Failed", "cancelled": "Cancelled", "queued": "Requeued"}.get(
            status, status
        )
        if status == "queued":
            j.worker_pid, j.finished_at = None, None
        a = s.get(Analysis, j.analysis_id)
        if a is not None:
            a.status, a.error = status, error
            a.finished_at = None if status == "queued" else now
            s.add(a)
        s.add(j)
        s.commit()


def _complete(eng: Engine, job_id: int, out: dict) -> None:
    with Session(eng) as s:
        j = s.get(Job, job_id)
        a = s.get(Analysis, j.analysis_id)
        im = s.get(Image, j.image_id)
        now = utcnow()
        for k, v in out.items():
            setattr(a, k, v)
        a.status, a.error, a.finished_at = "done", "", now
        cur = s.get(Analysis, im.current_analysis_id) if im and im.current_analysis_id else None
        if im is not None and (cur is None or cur.status != "done" or cur.revision <= a.revision):
            im.current_analysis_id = a.id
            s.add(im)
        j.status, j.progress, j.finished_at, j.updated_at = "done", 1.0, now, now
        j.message = f"Done: {a.n_fragments} fragments"
        s.add_all([a, j])
        s.commit()


def execute_job(eng: Engine, storage: Storage, job_id: int) -> str:
    """Run one claimed job to completion; returns its final status."""
    with Session(eng) as s:
        j = s.get(Job, job_id)
        a = s.get(Analysis, j.analysis_id) if j else None
        im = s.get(Image, j.image_id) if j else None
        if j is None or a is None or im is None:
            if j is not None:
                _finish(eng, job_id, "failed", error="The photo or analysis was deleted.")
            return "failed"
        a.status = "running"
        s.add(a)
        s.commit()
        snap = {
            "analysis_id": a.id,
            "kind": a.kind,
            "parent_id": a.parent_id,
            "seg_key": a.seg_key,
            "inputs": dict(a.inputs),
            "settings": dict(a.settings),
            "sha": im.sha256,
            "mime": im.mime,
        }
    rep = Reporter(eng, job_id)
    hb = Heartbeat(eng, job_id)
    hb.start()
    try:
        out = _run(eng, storage, snap, rep)
    except JobCancelled:
        storage.remove_analysis(snap["analysis_id"])
        _finish(eng, job_id, "cancelled")
        return "cancelled"
    except PipelineError as exc:
        _finish(eng, job_id, "failed", error=str(exc))
        return "failed"
    except KeyboardInterrupt:
        _finish(eng, job_id, "queued")
        raise
    except Exception as exc:  # noqa: BLE001  (report any failure on the job instead of dying)
        log.exception("job %s failed", job_id)
        _finish(eng, job_id, "failed", error=f"Unexpected error ({exc.__class__.__name__}): {exc}")
        return "failed"
    finally:
        hb.stop()
    _complete(eng, job_id, out)
    return "done"


def run_worker(
    *,
    once: bool = False,
    db_url: str | None = None,
    storage: Storage | None = None,
    poll_s: float = 1.0,
    stop: threading.Event | None = None,
) -> int:
    """Process jobs until stopped (or, with ``once``, until the queue is empty). Returns jobs run."""
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    eng = init_db(db_url)
    storage = storage or Storage(DATA_DIR).ensure()
    done = 0
    last_sweep = -1e9
    log.info("worker %s ready", os.getpid())
    while stop is None or not stop.is_set():
        if time.monotonic() - last_sweep > 30:
            if n := requeue_stale(eng):
                log.info("requeued %d job(s) left by a stopped worker", n)
            last_sweep = time.monotonic()
        try:
            job_id = claim_next(eng)
        except OperationalError:  # database briefly locked: try again
            job_id = None
        if job_id is None:
            if once:
                break
            time.sleep(poll_s)
            continue
        log.info("job %s started", job_id)
        status = execute_job(eng, storage, job_id)
        log.info("job %s %s", job_id, status)
        done += 1
    return done
