from __future__ import annotations

import json
from datetime import datetime

import pytest

from granulo.sensors import (
    CsvTableAdapter,
    JsonAdapter,
    SensorDataError,
    adapter_for,
    adapters,
    normalise,
    number,
    parse_time,
    sieve_curve,
    size_at_passing,
)

from .conftest import CLASSICAL, new_project, ready_image

CSV = CsvTableAdapter()


def test_registry_and_file_types():
    names = {a.name for a in adapters()}
    assert {"exif", "csv", "json"} <= names
    assert adapter_for("sieve.CSV").name == "csv"
    assert adapter_for("feed.json").name == "json"
    assert adapter_for("photo.jpg") is None and adapter_for("noext") is None


def test_numbers_dates_and_headers():
    assert number("3,5") == 3.5 and number(" 12.25 ") == 12.25 and number("85 %") == 85 and number("") is None
    with pytest.raises(SensorDataError, match="not a number"):
        number("abc")
    assert normalise("Size (mm)") == "size" and normalise("Percent passing [%]") == "percent_passing"
    assert parse_time("2026-12-07") == datetime(2026, 12, 7)
    assert parse_time("07/12/2026 14:30") == datetime(2026, 12, 7, 14, 30)
    assert parse_time("2026-12-07T14:30:00Z").tzinfo is not None
    assert parse_time("") is None
    with pytest.raises(SensorDataError, match="not a date"):
        parse_time("yesterday")


def test_payload_and_sieve_tables():
    recs = CSV.parse(b"photo,tonnes\nIMG_0012.jpg,231.5\nIMG_0013.jpg,\n", "payload.csv")
    assert len(recs) == 1 and recs[0].kind == "payload" and recs[0].image == "IMG_0012.jpg"
    assert recs[0].payload == {"tonnes": 231.5}

    sieve = "project,size (in),passing (%)\nB1,1,20\nB1,4,60\nB1,12,95\nB2,1,30\nB2,10,90\n"
    recs = CSV.parse(sieve.encode(), "sieve.csv")
    assert [r.project for r in recs] == ["B1", "B2"]
    assert recs[0].payload["sizes_mm"] == pytest.approx([25.4, 101.6, 304.8])
    assert recs[0].payload["passing_pct"] == [20, 60, 95]


def test_tables_that_cannot_be_read():
    with pytest.raises(SensorDataError, match="header row"):
        CSV.parse(b"size,passing\n", "x.csv")
    with pytest.raises(SensorDataError, match="No known columns"):
        CSV.parse(b"colour,mood\nred,happy\n", "x.csv")
    with pytest.raises(SensorDataError, match="Row 3"):
        CSV.parse(b"size,passing\n4,5\nfour,5\n", "x.csv")


def test_json_records():
    js = JsonAdapter()
    one = {
        "kind": "payload",
        "payload": {"tonnes": 220},
        "project": "B1",
        "image": "a.jpg",
        "recorded_at": "2026-12-07",
    }
    recs = js.parse(
        json.dumps({"records": [one, {"kind": "lidar_scan", "payload": {"points": 1}}]}).encode(), "f.json"
    )
    assert (
        [r.kind for r in recs] == ["payload", "lidar_scan"] and recs[0].project == "B1" and recs[1].line == 2
    )
    assert js.parse(json.dumps([one]).encode(), "f.json")[0].image == "a.jpg"
    for bad, msg in [
        ({"rows": []}, "list of records"),
        ([{"payload": {}}], "needs a 'kind'"),
        ([{"kind": "x", "payload": [1]}], "must be an object"),
        ([3], "not an object"),
    ]:
        with pytest.raises(SensorDataError, match=msg):
            js.parse(json.dumps(bad).encode(), "f.json")
    with pytest.raises(SensorDataError, match="not valid JSON"):
        js.parse(b"{oops", "f.json")


def test_sieve_records_are_checked_and_read():
    sizes, passing = sieve_curve({"sizes_mm": [100, 10, 1000], "passing_pct": [50, 20, 100]})
    assert sizes == [10, 100, 1000] and passing == [20, 50, 100]
    for bad, msg in [
        ({"sizes_mm": [10, 20], "passing_pct": [50]}, "same number"),
        ({"sizes_mm": [10], "passing_pct": [50]}, "at least two"),
        ({"sizes_mm": [10, 20], "passing_pct": [60, 40]}, "must not drop"),
        ({"sizes_mm": [0, 20], "passing_pct": [10, 40]}, "positive"),
        ({"sizes_mm": [10, 20], "passing_pct": [10, 140]}, "between 0 and 100"),
        ({"sizes_mm": "10,20", "passing_pct": [10, 40]}, "list of numbers"),
    ]:
        with pytest.raises(SensorDataError, match=msg):
            sieve_curve(bad)
    # log-linear interpolation: halfway in passing between 0.1 m and 1 m is sqrt(0.1) m
    assert size_at_passing([0.1, 1.0], [0.2, 0.8], 0.5) == pytest.approx(0.1**0.5)
    assert size_at_passing([0.1, 1.0], [0.2, 0.8], 0.9) is None


def _import(c, name: str, text: str, project_id: int | None = None):
    data = {"project_id": str(project_id)} if project_id is not None else {}
    return c.post(
        "/api/v1/sensor-records/import", files={"file": (name, text.encode(), "text/csv")}, data=data
    )


def test_imports_apply_what_the_app_understands(env, pile_png):
    c = env.client
    b, im = ready_image(env, pile_png, "3480-127")
    other = new_project(c, "3480-128")

    r = _import(
        c,
        "sieves.csv",
        "Project;Size (mm);Passing (%)\n3480-127;25,5;10\n3480-127;200;80\n3480-128;25;20\n3480-128;200;90\n"
        "3480-999;25;1\n3480-999;200;9\n;25;1\n;200;9\n",
    )
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["adapter"] == "csv" and out["records"] == 4
    assert [a["project"] for a in out["applied"]] == ["3480-127", "3480-128"]
    reasons = {s["where"]: s["reason"] for s in out["skipped"]}
    assert "No project named '3480-999'" in reasons["Row 6"] and "No project given" in reasons["Row 8"]
    assert len(c.get(f"/api/v1/projects/{other['id']}/sensor-records").json()) == 1

    r = _import(c, "payload.csv", "photo,tonnes\npile.png,250\nmissing.jpg,200\npile,-3\n", b["id"])
    out = r.json()
    assert [a["note"] for a in out["applied"]] == ["Weight of pile.png set to 250 t"]
    assert "no photo named 'missing.jpg'" in out["skipped"][0]["reason"]
    assert "positive" in out["skipped"][1]["reason"]
    assert c.get(f"/api/v1/images/{im['id']}").json()["weight"] == 250

    r = _import(c, "sieve.csv", "size (mm),passing (%)\n25,8\n100,30\n300,70\n1000,100\n", b["id"])
    assert r.json()["applied"][0]["note"] == "Sieve result with 4 sizes"

    r = c.post(
        f"/api/v1/sensor-records?project_id={b['id']}",
        json={
            "records": [
                {
                    "kind": "drone_flight",
                    "payload": {"gsd_cm": 1.2},
                    "recorded_at": "2026-12-07T10:00:00+02:00",
                },
                {"kind": "payload", "payload": {"tonnes": 230}},
            ]
        },
    )
    out = r.json()
    assert out["adapter"] == "api" and out["applied"][0]["note"] == "Stored"
    assert "needs the photo" in out["skipped"][0]["reason"] and out["skipped"][0]["where"] == "Record 2"

    recs = c.get(f"/api/v1/projects/{b['id']}/sensor-records").json()
    kinds = sorted(r["kind"] for r in recs)
    assert kinds == ["drone_flight", "payload", "sieve", "sieve"]
    drone = next(r for r in recs if r["kind"] == "drone_flight")
    assert drone["kind_label"] == "Drone flight" and drone["recorded_at"].startswith("2026-12-07T08:00")
    pay = next(r for r in recs if r["kind"] == "payload")
    assert pay["image"] == "pile.png" and pay["image_id"] == im["id"]
    assert len(c.get(f"/api/v1/projects/{b['id']}/sensor-records?kind=sieve").json()) == 2

    assert c.delete(f"/api/v1/sensor-records/{drone['id']}").status_code == 204
    assert len(c.get(f"/api/v1/projects/{b['id']}/sensor-records").json()) == 3

    assert _import(c, "notes.docx", "x", b["id"]).status_code == 415
    r = _import(c, "bad.csv", "size,passing\n4,five\n", b["id"])
    assert r.status_code == 422 and "Row 2" in r.json()["detail"]
    assert c.get("/api/v1/sensor-adapters").json()[0]["name"]


def test_results_show_sieving_and_trends(env, pile_png):
    c = env.client
    b, im = ready_image(env, pile_png, "T-1")
    empty = new_project(c, "T-0")
    assert c.post(f"/api/v1/images/{im['id']}/analyses", json=CLASSICAL).status_code == 202
    assert env.work() == 1

    res = c.get(f"/api/v1/projects/{b['id']}/results").json()
    r = res["results"]
    assert set(r["sizes"]) == {"P50", "P80"}
    assert r["mean"]["value"] > 0 and 0 <= r["fines"]["value"] <= 1
    photo = res["photos"][0]
    assert photo["p50"] == pytest.approx(r["sizes"]["P50"]["value"]) and photo["mean"] > 0
    rows = {x["project_id"]: x for x in c.get("/api/v1/trends").json()["projects"]}
    row = rows[b["id"]]
    assert row["p50"] == pytest.approx(r["sizes"]["P50"]["value"])
    assert row["mean"] == pytest.approx(r["mean"]["value"]) and row["fines"] == pytest.approx(
        r["fines"]["value"]
    )
    assert rows[empty["id"]]["n_photos"] == 0

    _import(c, "sieve.csv", "size (mm),passing (%)\n25,8\n100,30\n300,70\n1000,100\n", b["id"])
    ref = c.get(f"/api/v1/projects/{b['id']}/results").json()["reference"]
    assert len(ref) == 1 and ref[0]["sizes"] == pytest.approx([0.025, 0.1, 0.3, 1.0])
    assert 0.1 < ref[0]["p50"] < 0.3 and ref[0]["passing"][-1] == 1.0
