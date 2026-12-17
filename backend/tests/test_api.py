from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timedelta

import cv2
import numpy as np
import psutil
import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session

from granulo import segment as seg_base
from granulo import segment_cellpose as seg_custom
from granulo import settings as settings_mod
from granulo.api import create_app
from granulo.db import Analysis, Job, dispose_engine, utcnow
from granulo.segment import Engine
from granulo.segment import get_engine as get_seg_engine
from granulo.worker import claim_next, execute_job, requeue_stale

from .conftest import CLASSICAL, REPO, new_project, ready_image, upload


def _t(s: str) -> datetime:
    """An API time (UTC, with or without a zone) as a naive UTC datetime."""
    return datetime.fromisoformat(s.replace("Z", "+00:00")).replace(tzinfo=None)


def test_health_and_registries(env):
    c = env.client
    assert c.get("/api/v1/health").json() == {"status": "ok"}
    engines = {e["name"]: e for e in c.get("/api/v1/engines").json()}
    assert {"classical", "hybrid", "sam2-auto", "cellpose"} <= set(engines)
    assert engines["classical"]["available"]
    models = {m["key"] for m in c.get("/api/v1/distribution-models").json()}
    assert models == {"rosin_rammler", "kuz_ram", "swebrec", "ggs", "tcm"}


class _ClassicalWeights(Engine):
    """A 'trained model' runner for tests: takes a weights path, outlines with the classical engine."""

    name = "test-runner"
    label = "Test runner"
    model_param = "weights"
    default_params = {"weights": "", "min_fragment_px": 12}

    def segment(self, rgb, roi_mask, k_map, params=None, progress=None):
        return get_seg_engine("classical").segment(rgb, roi_mask, k_map, {"min_fragment_px": 12})


def test_trained_model_runs_and_is_recorded(env, pile_png, monkeypatch):
    monkeypatch.setattr(seg_custom, "ROOT", env.tmp / "custom")
    monkeypatch.setitem(seg_base._REGISTRY, _ClassicalWeights.name, _ClassicalWeights())
    weights = env.tmp / "pile-v1.pt"
    weights.write_bytes(b"trained weights, version 1")
    seg_custom.register_model(weights, "pile", "Synthetic piles", engine="test-runner", photo_type="handheld")
    c = env.client
    listed = {e["name"]: e for e in c.get("/api/v1/engines").json()}
    assert listed["custom:pile"]["available"] and listed["custom:pile"]["custom"]
    assert listed["custom:pile"]["photo_type"] == "handheld" and not listed["classical"]["custom"]

    _, im = ready_image(env, pile_png)
    run = {"settings": {"segmentation": {"engine": "custom:pile"}}}
    a = c.post(f"/api/v1/images/{im['id']}/analyses", json=run).json()
    env.work()
    a = c.get(f"/api/v1/analyses/{a['id']}").json()
    assert a["status"] == "done" and a["engine"] == "custom:pile" and a["n_fragments"] > 0
    with Session(env.engine) as s:
        sha = s.get(Analysis, a["id"]).model_sha
    assert sha == hashlib.sha256(b"trained weights, version 1").hexdigest()

    # the same inputs reuse the detection; new weights under the same name do not
    again = c.post(f"/api/v1/images/{im['id']}/analyses", json=run).json()
    env.work()
    assert c.get(f"/api/v1/analyses/{again['id']}").json()["meta"].get("cached_from") == a["id"]
    weights.write_bytes(b"trained weights, version 2 (more photos)")
    seg_custom.register_model(weights, "pile", "Synthetic piles", engine="test-runner", replace=True)
    fresh = c.post(f"/api/v1/images/{im['id']}/analyses", json=run).json()
    env.work()
    assert "cached_from" not in c.get(f"/api/v1/analyses/{fresh['id']}").json()["meta"]
    with Session(env.engine) as s:
        assert s.get(Analysis, fresh["id"]).model_sha == hashlib.sha256(weights.read_bytes()).hexdigest()

    # an unknown engine is refused when queuing
    r = c.post(
        f"/api/v1/images/{im['id']}/analyses", json={"settings": {"segmentation": {"engine": "custom:gone"}}}
    )
    assert r.status_code == 422 and "Unknown segmentation engine" in r.json()["detail"]


def test_upload_sniffs_content_not_extension(env):
    """hand2.png is really a WebP: stored and reported as such; re-uploading returns the same record."""
    data = (REPO / "hand2.png").read_bytes()
    b = new_project(env.client)
    out = upload(env.client, b["id"], ("hand2.png", data, "image/png"))
    assert out["errors"] == []
    im = out["images"][0]
    assert (im["mime"], im["width"], im["height"], im["status"]) == ("image/webp", 1152, 864, "new")
    assert env.storage.original(im["sha256"], im["mime"]).suffix == ".webp"
    for kind in ("preview", "thumb", "original"):
        r = env.client.get(f"/api/v1/images/{im['id']}/{kind}")
        assert r.status_code == 200
    assert env.client.get(f"/api/v1/images/{im['id']}/preview").headers["content-type"] == "image/jpeg"
    again = upload(env.client, b["id"], ("copy.png", data, "image/png"))
    assert again["images"][0]["id"] == im["id"]
    assert len(env.client.get(f"/api/v1/projects/{b['id']}/images").json()) == 1


def test_upload_rejects_non_images(env):
    b = new_project(env.client)
    r = env.client.post(
        f"/api/v1/projects/{b['id']}/images", files=[("files", ("notes.png", b"not an image", "image/png"))]
    )
    assert r.status_code == 415
    assert "notes.png" in r.json()["detail"]


def test_scale_detection_and_field(env, pile, pile_png):
    b, im = ready_image(env, pile_png)
    refs = env.client.get(f"/api/v1/images/{im['id']}/scale-refs").json()
    assert {r["kind"] for r in refs} == {"sphere"} and {r["source"] for r in refs} == {"auto"}
    h = pile.labels.shape[0]
    for r in refs:  # the balls give the true local scale
        k_true = pile.k_top + (pile.k_bottom - pile.k_top) * r["y"] / (h - 1)
        assert r["k"] == pytest.approx(k_true, rel=0.04)
    f = env.client.get(f"/api/v1/images/{im['id']}/scale-field").json()
    assert f["ok"] and f["model"] == "rows" and f["n_refs"] == 2
    assert f["k_min"] == pytest.approx(pile.k_top, rel=0.06) and f["k_max"] == pytest.approx(
        pile.k_bottom, rel=0.06
    )

    # a drawn circle snaps to the ball outline
    ball = min(refs, key=lambda r: r["y"])
    r = env.client.post(
        f"/api/v1/images/{im['id']}/scale-refs",
        json={
            "kind": "sphere",
            "cx": ball["x"] + 3,
            "cy": ball["y"] - 2,
            "radius_px": 0.6 * ball["meta"]["minor_px"],
        },
    )
    assert r.status_code == 201, r.text
    snapped = r.json()
    assert snapped["meta"]["snapped"] and snapped["k"] == pytest.approx(ball["k"], rel=0.03)
    line = env.client.post(
        f"/api/v1/images/{im['id']}/scale-refs",
        json={"kind": "line", "x1": 100, "y1": 300, "x2": 400, "y2": 300, "length_m": 1.5},
    ).json()
    assert line["k"] == pytest.approx(200.0)
    for extra in (snapped, line):
        assert env.client.delete(f"/api/v1/scale-refs/{extra['id']}").status_code == 204
    # running again replaces the automatic balls instead of adding duplicates
    env.client.post(f"/api/v1/images/{im['id']}/scale-refs/detect", json={"kind": "sphere"})
    assert len(env.client.get(f"/api/v1/images/{im['id']}/scale-refs").json()) == 2


def test_click_a_ball_and_change_its_size(env, pile_png):
    c = env.client
    _, im = ready_image(env, pile_png)
    refs, field = f"/api/v1/images/{im['id']}/scale-refs", f"/api/v1/images/{im['id']}/scale-field"
    far, near = sorted(c.get(refs).json(), key=lambda r: r["y"])
    click = {"kind": "sphere", "cx": far["x"] + 2, "cy": far["y"] - 2}

    r = c.post(refs, json=click)
    assert r.status_code == 409 and "already marked" in r.json()["detail"]
    c.delete(f"/api/v1/scale-refs/{far['id']}")
    r = c.post(refs, json={**click, "cx": 5, "cy": 5, "reach_px": 1e6})  # the reach has a limit
    assert r.status_code == 422 and "No magenta ball" in r.json()["detail"]
    assert len(c.get(refs).json()) == 1  # nothing was added
    r = c.post(refs, json={**click, "diameter_m": 0.5})
    assert r.status_code == 201, r.text
    ball = r.json()
    assert ball["source"] == "manual" and ball["meta"]["diameter_m"] == 0.5
    assert ball["k"] == pytest.approx(far["k"] / 2, rel=0.01)

    # one ball, then every ball: the scale follows at once
    r = c.patch(f"/api/v1/scale-refs/{ball['id']}", json={"diameter_m": 0.25})
    assert [b["id"] for b in r.json()] == [ball["id"]] and r.json()[0]["k"] == pytest.approx(
        far["k"], rel=0.01
    )
    before = c.get(field).json()
    r = c.patch(f"/api/v1/scale-refs/{ball['id']}", json={"diameter_m": 0.5, "all_balls": True})
    assert len(r.json()) == 2 and {b["meta"]["diameter_m"] for b in r.json()} == {0.5}
    after = c.get(field).json()
    assert after["k_min"] == pytest.approx(before["k_min"] / 2) and after["k_max"] == pytest.approx(
        before["k_max"] / 2
    )

    assert c.patch(f"/api/v1/scale-refs/{near['id']}", json={"diameter_m": 0}).status_code == 422
    line = c.post(
        refs, json={"kind": "line", "x1": 100, "y1": 300, "x2": 400, "y2": 300, "length_m": 1}
    ).json()
    assert c.patch(f"/api/v1/scale-refs/{line['id']}", json={"diameter_m": 0.3}).status_code == 422


def test_analysis_needs_a_scale_when_the_default_scale_is_off(env, pile_png):
    b = new_project(env.client, settings={"scale": {"use_default": False}})
    im = upload(env.client, b["id"], ("pile.png", pile_png, "image/png"))["images"][0]
    for r in env.client.get(f"/api/v1/images/{im['id']}/scale-refs").json():  # the balls found on upload
        env.client.delete(f"/api/v1/scale-refs/{r['id']}")
    r = env.client.post(f"/api/v1/images/{im['id']}/analyses", json=CLASSICAL)
    assert r.status_code == 409 and "scale reference" in r.json()["detail"]


def test_job_lifecycle_results_cache_and_stream(env, pile, pile_png):
    c = env.client
    b, im = ready_image(env, pile_png)
    r = c.post(f"/api/v1/images/{im['id']}/analyses", json=CLASSICAL)
    assert r.status_code == 202, r.text
    a = r.json()
    assert a["status"] == "queued" and a["job"]["status"] == "queued" and a["engine"] == "classical"
    assert c.get(f"/api/v1/images/{im['id']}").json()["status"] == "queued"

    assert env.work() == 1
    a = c.get(f"/api/v1/analyses/{a['id']}").json()
    assert a["status"] == "done", a["error"]
    assert a["job"]["status"] == "done" and a["job"]["progress"] == 1.0
    assert a["n_fragments"] > 100 and a["scale"]["model"] == "rows"
    # the whole run is timed on its own: stage timings overlap and must not be added up
    assert a["timings"]["run"] >= a["timings"]["total"] > 0
    img = c.get(f"/api/v1/images/{im['id']}").json()
    assert img["status"] == "done" and img["current_analysis_id"] == a["id"]

    ov = c.get(f"/api/v1/analyses/{a['id']}/overlay.png")
    assert ov.status_code == 200 and ov.content[:8] == b"\x89PNG\r\n\x1a\n"
    assert c.get(f"/api/v1/analyses/{a['id']}/labels.png").status_code == 200
    frags = c.get(f"/api/v1/analyses/{a['id']}/fragments").json()
    assert frags["count"] == a["n_fragments"] and 0 < frags["working_scale"] <= 1

    res = c.get(f"/api/v1/analyses/{a['id']}/results").json()
    p50 = res["sizes"]["P50"]
    assert p50["source"] == "measured" and abs(p50["value"] / pile.truth_at(0.5) - 1) < 0.8
    assert res["fits"]["swebrec"]["success"]

    project = c.get(f"/api/v1/projects/{b['id']}/results").json()
    assert project["results"]["n_photos"] == 1 and project["photos"][0]["image_id"] == im["id"]
    bl = c.get(f"/api/v1/projects/{b['id']}").json()
    assert bl["summary"]["n_photos"] == 1
    # the project's last activity follows its photos' detections, not only edits to the project itself
    assert _t(bl["last_activity"]) >= _t(a["finished_at"]) > _t(bl["updated_at"])
    assert bl["last_activity"].endswith("Z")  # a time without its zone would be read as local time

    # the progress stream replays the finished job and ends
    with c.stream("GET", f"/api/v1/jobs/events?ids={a['job']['id']}") as s:
        assert s.headers["content-type"].startswith("text/event-stream")
        events = [ln for ln in s.iter_lines() if ln.startswith(("event:", "data:"))]
    assert events[0] == "event: job" and json.loads(events[1][5:])["status"] == "done"
    assert events[-2] == "event: end"

    # identical inputs reuse the label map instead of segmenting again
    a2 = c.post(f"/api/v1/images/{im['id']}/analyses", json=CLASSICAL).json()
    env.work()
    a2 = c.get(f"/api/v1/analyses/{a2['id']}").json()
    assert a2["status"] == "done" and a2["meta"]["cached_from"] == a["id"] and a2["revision"] == 2
    assert a2["n_fragments"] == a["n_fragments"]

    # re-measure with another size definition keeps the outlines
    a3 = c.post(
        f"/api/v1/analyses/{a2['id']}/remeasure", json={"settings": {"psd": {"size_metric": "ecd"}}}
    ).json()
    assert a3["kind"] == "measure"
    env.work()
    a3 = c.get(f"/api/v1/analyses/{a3['id']}").json()
    assert a3["status"] == "done" and a3["meta"]["labels_from"] == a2["id"]
    assert c.get(f"/api/v1/images/{im['id']}").json()["current_analysis_id"] == a3["id"]
    revs = [x["revision"] for x in c.get(f"/api/v1/images/{im['id']}/analyses").json()]
    assert revs == [3, 2, 1]


def test_cancel_queued_and_running_jobs(env, pile_png):
    c = env.client
    _, im = ready_image(env, pile_png)
    a = c.post(f"/api/v1/images/{im['id']}/analyses", json=CLASSICAL).json()
    j = c.post(f"/api/v1/jobs/{a['job']['id']}/cancel").json()
    assert j["status"] == "cancelled"
    assert c.get(f"/api/v1/analyses/{a['id']}").json()["status"] == "cancelled"
    assert env.work() == 0

    a = c.post(f"/api/v1/images/{im['id']}/analyses", json=CLASSICAL).json()
    jid = claim_next(env.engine)
    assert jid == a["job"]["id"]
    j = c.post(f"/api/v1/jobs/{jid}/cancel").json()
    assert j["status"] == "running" and j["cancel_requested"]
    assert execute_job(env.engine, env.storage, jid) == "cancelled"
    assert c.get(f"/api/v1/jobs/{jid}").json()["status"] == "cancelled"
    assert c.get(f"/api/v1/analyses/{a['id']}").json()["status"] == "cancelled"
    assert not env.storage.analysis_dir(a["id"]).exists()


def _dead_pid() -> int:
    pid = 4_000_000
    while psutil.pid_exists(pid):
        pid += 1
    return pid


def test_jobs_of_a_dead_worker_are_requeued(env, pile_png):
    c = env.client
    _, im = ready_image(env, pile_png)
    a = c.post(f"/api/v1/images/{im['id']}/analyses", json=CLASSICAL).json()
    jid = claim_next(env.engine, pid=_dead_pid())
    assert requeue_stale(env.engine) == 1
    assert c.get(f"/api/v1/jobs/{jid}").json()["status"] == "queued"

    # alive worker but silent for too long -> also requeued; after 3 attempts the job fails
    for _ in range(3):
        claim_next(env.engine, pid=os.getpid())
        with Session(env.engine) as s:
            job = s.get(Job, jid)
            job.heartbeat_at = utcnow() - timedelta(minutes=10)
            s.add(job)
            s.commit()
        requeue_stale(env.engine)
    j = c.get(f"/api/v1/jobs/{jid}").json()
    assert j["status"] == "failed" and j["attempts"] == 3
    assert c.get(f"/api/v1/analyses/{a['id']}").json()["status"] == "failed"


def test_settings_validation_and_project_overrides(env):
    c = env.client
    r = c.post("/api/v1/projects", json={"name": "bad", "settings": {"psd": {"fines": "magic"}}})
    assert r.status_code == 422 and "psd.fines" in r.json()["detail"]
    b = new_project(c, "ok", settings={"fit": {"primary_model": "rosin_rammler"}})
    r = c.patch(f"/api/v1/projects/{b['id']}", json={"settings": {"report": {"fines_m": 0.0}}})
    assert r.status_code == 422
    r = c.patch(f"/api/v1/projects/{b['id']}", json={"notes": "bench 3", "location": "Pit 2"})
    assert r.json()["notes"] == "bench 3" and r.json()["settings"]["fit"]["primary_model"] == "rosin_rammler"


def test_site_settings_file(env):
    c = env.client
    s = c.get("/api/v1/settings").json()
    assert s["effective"]["scale"]["sphere_diameter_m"] == 0.25 and s["site_file"] == {}
    r = c.put("/api/v1/settings", json={"scale": {"sphere_diameter_m": 0.3, "sphere_color": "blue"}})
    assert r.status_code == 200, r.text
    assert r.json()["site_file"] == {"scale": {"sphere_diameter_m": 0.3, "sphere_color": "blue"}}
    assert c.get("/api/v1/settings").json()["effective"]["scale"]["sphere_color"] == "blue"
    assert c.put("/api/v1/settings", json={"scale": {"sphere_color": "purple"}}).status_code == 422


def test_edits_make_revisions_and_undo(env, pile_png):
    c = env.client
    _, im = ready_image(env, pile_png)
    a = c.post(f"/api/v1/images/{im['id']}/analyses", json=CLASSICAL).json()
    env.work()
    a = c.get(f"/api/v1/analyses/{a['id']}").json()
    gone = [f["id"] for f in c.get(f"/api/v1/analyses/{a['id']}/fragments").json()["items"][:3]]

    r = c.post(f"/api/v1/analyses/{a['id']}/edits", json={"ops": [{"op": "delete", "ids": gone}]})
    assert r.status_code == 201, r.text
    e = r.json()
    assert (e["kind"], e["parent_id"], e["status"], e["revision"]) == (
        "edit",
        a["id"],
        "done",
        a["revision"] + 1,
    )
    assert e["n_fragments"] == a["n_fragments"] - 3 and e["timings"]["run"] > 0
    assert e["edit"] == {"ops": [{"op": "delete", "ids": gone}]} and e["job"] is None
    assert c.get(f"/api/v1/images/{im['id']}").json()["current_analysis_id"] == e["id"]
    left = {f["id"] for f in c.get(f"/api/v1/analyses/{e['id']}/fragments").json()["items"]}
    assert not left & set(gone)
    assert c.get(f"/api/v1/analyses/{e['id']}/overlay.png").status_code == 200
    assert c.get(f"/api/v1/analyses/{e['id']}/results").json()["sizes"]["P50"]["value"] > 0

    # edits stack: outline a rock by hand on top of the first edit
    poly = [[100, 400], [170, 400], [170, 460], [100, 460]]
    r = c.post(f"/api/v1/analyses/{e['id']}/edits", json={"ops": [{"op": "add", "polygon": poly}]})
    assert r.status_code == 201, r.text
    e2 = r.json()
    assert e2["parent_id"] == e["id"] and e2["revision"] == e["revision"] + 1

    # a bad edit is refused with the reason, and the current revision stays
    bad = c.post(f"/api/v1/analyses/{e2['id']}/edits", json={"ops": [{"op": "merge", "ids": gone[:2]}]})
    assert bad.status_code == 422 and "not in this detection" in bad.json()["detail"]
    assert (
        c.post(
            f"/api/v1/analyses/{e2['id']}/edits", json={"ops": [{"op": "split", "line": [[1, 1]]}]}
        ).status_code
        == 422
    )
    assert c.get(f"/api/v1/images/{im['id']}").json()["current_analysis_id"] == e2["id"]

    # undo = make the parent current again
    r = c.patch(f"/api/v1/images/{im['id']}", json={"current_analysis_id": e["id"]})
    assert r.status_code == 200 and r.json()["current_analysis_id"] == e["id"]

    # edits go on the outlines in use: a stale tab editing the undone revision is refused, nothing changes
    stale = c.post(f"/api/v1/analyses/{e2['id']}/edits", json={"ops": [{"op": "delete", "ids": [min(left)]}]})
    assert stale.status_code == 409 and "Reload the photo" in stale.json()["detail"]
    assert c.get(f"/api/v1/images/{im['id']}").json()["current_analysis_id"] == e["id"]


def test_area_roi_and_delete_project_removes_files(env, pile_png):
    c = env.client
    b, im = ready_image(env, pile_png)
    sugg = c.post(f"/api/v1/images/{im['id']}/area-suggestions")
    assert sugg.status_code == 200 and isinstance(sugg.json(), list)
    roi = {"include": [[[0, 0], [900, 0], [900, 675], [0, 675]]], "exclude": [[[10, 10], [60, 10], [60, 60]]]}
    r = c.patch(f"/api/v1/images/{im['id']}", json={"roi": roi, "weight": 120.0})
    assert (
        r.status_code == 200
        and r.json()["roi"]["exclude"][0][2] == [60.0, 60.0]
        and r.json()["weight"] == 120.0
    )
    a = c.post(f"/api/v1/images/{im['id']}/analyses", json=CLASSICAL).json()
    env.work()
    with Session(env.engine) as s:
        assert s.get(Analysis, a["id"]).inputs["roi"]["exclude"]
    assert env.storage.analysis_dir(a["id"]).exists()
    original = env.storage.original(im["sha256"], im["mime"])
    assert original.exists()
    assert c.delete(f"/api/v1/projects/{b['id']}").status_code == 204
    assert not env.storage.analysis_dir(a["id"]).exists() and not original.exists()
    assert c.get(f"/api/v1/images/{im['id']}").status_code == 404


API = "/api/v1"


@pytest.fixture(scope="module")
def plain_png() -> bytes:
    """Textured photo with no scale object in it."""
    rgb = np.random.default_rng(5).integers(70, 150, (300, 400, 3), np.uint8)
    ok, buf = cv2.imencode(".png", rgb)
    assert ok
    return buf.tobytes()


def _refs(c, image_id: int) -> list[dict]:
    return c.get(f"{API}/images/{image_id}/scale-refs").json()


def _field(c, image_id: int) -> dict:
    return c.get(f"{API}/images/{image_id}/scale-field").json()


def test_upload_finds_the_scale_balls_and_sets_the_default_area(env, pile, pile_png):
    c = env.client
    b = new_project(c)
    im = upload(c, b["id"], ("pile.png", pile_png, "image/png"))["images"][0]
    refs = _refs(c, im["id"])
    assert (
        len(refs) == 2 and {r["source"] for r in refs} == {"auto"} and {r["kind"] for r in refs} == {"sphere"}
    )
    f = _field(c, im["id"])
    assert f["ok"] and f["source"] == "objects" and f["model"] == "rows"
    # the scene widths along the top and bottom edges follow from the balls' scale
    assert f["top_width_m"] == pytest.approx(900 / pile.k_top, rel=0.08)
    assert f["bottom_width_m"] == pytest.approx(900 / pile.k_bottom, rel=0.08)
    roi = c.get(f"{API}/images/{im['id']}").json()["roi"]
    assert roi["source"] == "default" and roi["include"] == []
    assert len(roi["exclude_labels"]) == len(roi["exclude"])
    # the balls are not rock: the default area leaves them out, and follows the scale references
    assert roi["exclude_labels"].count("Scale ball") == 2
    balls = [p for p, lab in zip(roi["exclude"], roi["exclude_labels"], strict=True) if lab == "Scale ball"]
    for r in refs:
        assert any(min(x for x, _ in p) < r["x"] < max(x for x, _ in p) for p in balls)
    assert c.delete(f"{API}/scale-refs/{refs[0]['id']}").status_code == 204
    roi = c.get(f"{API}/images/{im['id']}").json()["roi"]
    assert roi["exclude_labels"].count("Scale ball") == 1


def test_default_scale_when_no_scale_object_is_found(env, plain_png):
    c = env.client
    b = new_project(c, settings={"scale": {"default_top_width_m": 8.0, "default_bottom_width_m": 2.0}})
    im = upload(c, b["id"], ("plain.png", plain_png, "image/png"))["images"][0]
    refs = _refs(c, im["id"])
    assert {r["source"] for r in refs} == {"default"} and len(refs) == 2
    assert sorted(r["k"] for r in refs) == pytest.approx([400 / 8.0, 400 / 2.0])
    f = _field(c, im["id"])
    assert f["ok"] and f["source"] == "default" and f["model"] == "rows"
    assert f["top_width_m"] == pytest.approx(8.0) and f["bottom_width_m"] == pytest.approx(2.0)
    assert any(w.startswith("Default scale") for w in f["warnings"])
    assert not any(w.startswith("Two references") for w in f["warnings"])

    # a reference drawn by hand replaces the default scale
    line = {"kind": "line", "x1": 100, "y1": 150, "x2": 300, "y2": 150, "length_m": 1.0}
    assert c.post(f"{API}/images/{im['id']}/scale-refs", json=line).status_code == 201
    refs = _refs(c, im["id"])
    assert [r["source"] for r in refs] == ["manual"]
    assert _field(c, im["id"])["source"] == "objects"  # a known length in the photo


def test_scale_by_hand_from_scene_widths(env, pile_png):
    c = env.client
    b = new_project(c)
    im = upload(c, b["id"], ("pile.png", pile_png, "image/png"))["images"][0]
    r = c.post(
        f"{API}/images/{im['id']}/scale-refs/scene-widths", json={"top_width_m": 9.0, "bottom_width_m": 3.0}
    )
    assert r.status_code == 200, r.text
    f = r.json()
    assert f["source"] == "hand" and f["model"] == "rows"
    assert f["k_min"] == pytest.approx(900 / 9.0) and f["k_max"] == pytest.approx(900 / 3.0, rel=0.01)
    assert f["top_width_m"] == pytest.approx(9.0) and f["bottom_width_m"] == pytest.approx(3.0)
    assert any(w.startswith("Scale set by hand") for w in f["warnings"])
    refs = _refs(c, im["id"])  # the balls found on upload are replaced
    assert len(refs) == 2 and {r["source"] for r in refs} == {"manual"}
    bad = c.post(
        f"{API}/images/{im['id']}/scale-refs/scene-widths", json={"top_width_m": 0, "bottom_width_m": 3}
    )
    assert bad.status_code == 422


def test_skipping_every_step_analyses_with_the_defaults(env, plain_png):
    c = env.client
    b = new_project(c, settings=CLASSICAL["settings"])
    im = upload(c, b["id"], ("plain.png", plain_png, "image/png"))["images"][0]
    # an area edited by the user is kept when the defaults are applied again ...
    mine = {"include": [], "exclude": [[[0, 0], [50, 0], [50, 50]]]}
    roi = c.patch(f"{API}/images/{im['id']}", json={"roi": mine}).json()["roi"]
    assert roi["source"] == "user" and roi["exclude_labels"] == [""]
    r = c.post(f"{API}/images/{im['id']}/defaults", json={"scale": True, "area": True, "detect": True})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["image"]["roi"]["source"] == "user" and out["job"]["status"] == "queued"
    assert any(m.startswith("Detection: started") for m in out["messages"])
    assert env.work() == 1
    a = c.get(f"{API}/images/{im['id']}").json()
    assert a["status"] == "done" and a["current_analysis_id"]
    analysis = c.get(f"{API}/analyses/{a['current_analysis_id']}").json()
    assert analysis["engine"] == "classical" and analysis["scale"]["model"] == "rows"
    # ... unless replaced; detection is not started twice
    r = c.post(
        f"{API}/images/{im['id']}/defaults", json={"area": True, "detect": True, "replace": True}
    ).json()
    assert r["image"]["roi"]["source"] == "default" and r["job"] is None
    assert "Detection: already done." in r["messages"]


def test_analysis_without_references_uses_the_default_scale(env, plain_png):
    c = env.client
    b = new_project(c)
    im = upload(c, b["id"], ("plain.png", plain_png, "image/png"), defaults=False)["images"][0]
    assert _refs(c, im["id"]) == [] and c.get(f"{API}/images/{im['id']}").json()["roi"]["source"] is None
    r = c.post(f"{API}/images/{im['id']}/analyses", json=CLASSICAL)
    assert r.status_code == 202, r.text
    assert {x["source"] for x in _refs(c, im["id"])} == {"default"}
    env.work()
    # analysing the whole project does not skip a photo with no scale either
    b2 = new_project(c, "B-102")
    im2 = upload(c, b2["id"], ("plain.png", plain_png, "image/png"), defaults=False)["images"][0]
    q = c.post(f"{API}/projects/{b2['id']}/analyze", json=CLASSICAL).json()
    assert [a["image_id"] for a in q["queued"]] == [im2["id"]] and q["skipped"] == []


def test_upload_can_start_the_analysis(env, pile_png):
    c = env.client
    b = new_project(c, settings=CLASSICAL["settings"])
    r = c.post(
        f"{API}/projects/{b['id']}/images?analyze=true", files=[("files", ("p.png", pile_png, "image/png"))]
    )
    assert r.status_code == 201, r.text
    im = r.json()["images"][0]
    assert im["status"] == "queued" and im["n_refs"] == 2
    assert env.work() == 1
    assert c.get(f"{API}/images/{im['id']}").json()["status"] == "done"


def test_ui_pages_are_revalidated_and_hashed_assets_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(settings_mod, "DEFAULTS_FILE", tmp_path / "config" / "defaults.toml")
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><title>Granulo</title>", encoding="utf-8")
    (dist / "assets" / "index-abc123.js").write_text("console.log(1)", encoding="utf-8")
    db_url = f"sqlite:///{(tmp_path / 'granulo.db').as_posix()}"
    app = create_app(db_url=db_url, data_dir=tmp_path / "data", frontend_dir=dist)
    try:
        with TestClient(app) as client:
            for path in ("/", "/projects/1", "/trends"):
                r = client.get(path, headers={"Accept": "text/html"})
                assert r.status_code == 200 and "Granulo" in r.text
                assert r.headers["cache-control"] == "no-cache"
            r = client.get("/assets/index-abc123.js")
            assert r.status_code == 200
            assert r.headers["cache-control"] == "public, max-age=31536000, immutable"
            r = client.get("/api/v1/health")
            assert r.status_code == 200 and "cache-control" not in r.headers
    finally:
        dispose_engine(db_url)
