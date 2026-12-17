from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import zipfile
from pathlib import Path

import numpy as np
import openpyxl
import pytest

from granulo.distributions import get_model
from granulo.export import (
    ChartData,
    ReadOff,
    Units,
    curve_table,
    fits_table,
    grading_svg,
    log_ticks,
    project_csv,
    record_summary,
    sizes_table,
    workbook_bytes,
)
from granulo.report import render_report
from granulo.settings import Settings

from .conftest import CLASSICAL, ready_image
from .test_sensors import _import

SNAPSHOT = Path(__file__).parent / "snapshots" / "report.txt"


def sample_bundle(units: str = "mm") -> dict:
    sizes = [0.0125 * math.sqrt(2) ** k for k in range(-6, 19)]  # 1.6 mm ... 6.4 m
    sw = get_model("swebrec")
    theta = {"x50": 0.22, "xmax": 2.0, "b": 2.2}
    model = [float(v) for v in sw.cdf(np.array(sizes), theta)]
    wobble = [1 + 0.03 * math.sin(k) for k in range(len(sizes))]
    measured = [
        min(1.0, m * w) if 0.035 <= s <= 1.1 else None for s, m, w in zip(sizes, model, wobble, strict=True)
    ]
    rr = [1 - math.exp(-((s / 0.3) ** 1.1)) for s in sizes]
    st = Settings().model_dump(mode="json")
    st["report"]["units"] = units

    def fit(key, params, curve, primary_rmse, rank=None):
        return {
            "rank": rank,
            "model": key,
            "name": key,
            "params": params,
            "fixed": {},
            "derived": {},
            "rmse": primary_rmse,
            "r2": 0.995,
            "ks": 0.04,
            "n_points": 14,
            "x_range": [0.035, 1.1],
            "method": "lsq",
            "success": True,
            "message": "`ftol` termination condition is satisfied.",
            "warnings": [],
            "curve": curve,
        }

    return {
        "format": "granulo-project-export",
        "format_version": 1,
        "generated_at": "2026-12-09T20:30:00+00:00",
        "granulo_version": "0.1.0",
        "tz_offset_min": -300,
        "project": {
            "id": 7,
            "name": "3480-127",
            "site": {"id": 1, "name": "North pit"},
            "dated_at": "2026-12-07T21:52:00+00:00",
            "location": "Bench 3480",
            "notes": "",
        },
        "settings": st,
        "settings_hash": "ab" * 32,
        "results": {
            "curve": {
                "sizes": sizes,
                "passing": measured,
                "measured": [m is not None for m in measured],
                "x_min": 0.035,
                "x_max": 1.1,
                "method": "local_delesse",
                "weighting": "area",
                "warnings": [],
            },
            "fits": {
                "rosin_rammler": fit("rosin_rammler", {"xc": 0.3, "n": 1.1}, rr, 0.02, 2),
                "swebrec": fit("swebrec", theta, model, 0.012, 1),
            },
            "primary": "swebrec",
            "best": "swebrec",
            "sizes": {
                "P50": {"value": 0.22, "source": "measured"},
                "P80": {"value": 0.5, "source": "measured"},
            },
            "mean": {"value": 0.31, "source": "measured"},
            "fines": {"value": 0.084, "source": "model"},
            "band": {
                "level": 0.9,
                "lower": [None if m is None else m * 0.9 for m in measured],
                "upper": [None if m is None else min(1.0, m * 1.1) for m in measured],
                "size_ci": {"P50": [0.2, 0.25], "P80": [0.45, 0.56]},
                "n_boot": 400,
            },
            "outliers": [],
            "warnings": ["Only 2 photos: the range over photos is rough."],
            "n_photos": 2,
            "areas": {},
        },
        "photos": [
            {
                "index": i,
                "image_id": 10 + i,
                "analysis_id": 20 + i,
                "filename": f"IMG_00{i + 1}.jpg",
                "weight": 48.0 if i == 0 else None,
                "n_fragments": 300 + i,
                "x_min": 0.035,
                "x_max": 1.1,
                "p50": 0.21 + 0.02 * i,
                "p80": 0.5,
                "mean": 0.3,
                "fines": 0.08,
                "passing": measured,
                "taken_at": "2026-12-08T14:05:00+00:00",
                "width": 4000,
                "height": 3000,
                "sha256": "cd" * 32,
                "engine": "hybrid",
                "revision": 1,
                "model_sha": "",
                "settings_hash": "ef" * 32,
                "code_version": "0.1.0",
                "finished_at": "2026-12-08T15:00:00+00:00",
                "area_m2": 30.5,
                "pixel_near_m": 0.0028,
                "pixel_far_m": 0.0092,
                "scale_refs": 2,
                "scale_error": None,
                "warnings": ["Two references: scale is assumed to change only from top to bottom."]
                if i
                else [],
            }
            for i in range(2)
        ],
        "skipped": [{"image_id": 12, "filename": "IMG_003.jpg", "reason": "Not analysed yet"}],
        "warnings": [],
        "reference": [
            {
                "id": 3,
                "label": "Sieving 8 Dec 2026",
                "source": "csv",
                "recorded_at": None,
                "sizes": [0.025, 0.1, 0.3, 1.2],
                "passing": [0.06, 0.22, 0.58, 1.0],
                "p50": 0.245,
                "p80": 0.5,
            }
        ],
        "records": [
            {
                "kind": "payload",
                "kind_label": "Payload",
                "source": "csv",
                "image": "IMG_001.jpg",
                "recorded_at": None,
                "payload": {"tonnes": 48.0},
            },
            {
                "kind": "note",
                "kind_label": "Note",
                "source": "json",
                "image": None,
                "recorded_at": "2026-12-08T10:00:00+00:00",
                "payload": {"text": '=HYPERLINK("x")'},
            },
        ],
        "fragments": [
            {
                "photo": 0,
                "image_id": 10,
                "analysis_id": 20,
                "filename": "IMG_001.jpg",
                "rows": [
                    {
                        "size_m": 0.2,
                        "id": 1,
                        "area_px": 900,
                        "area_m2": 0.05,
                        "cx": 10.0,
                        "cy": 20.0,
                        "k_eff": 300.0,
                        "major_m": 0.3,
                        "minor_m": 0.2,
                        "ecd_m": 0.25,
                        "feret_min_m": 0.21,
                        "feret_max_m": 0.31,
                        "orientation_deg": 12.0,
                        "solidity": 0.9,
                        "radius_m": 0.16,
                        "touches_edge": False,
                        "minor_c_m": 0.2,
                        "major_c_m": 0.3,
                        "ht_weight": 1.2,
                    },
                    {
                        "size_m": 0.09,
                        "id": 2,
                        "area_px": 300,
                        "area_m2": 0.01,
                        "cx": 50.0,
                        "cy": 60.0,
                        "k_eff": 310.0,
                        "major_m": 0.12,
                        "minor_m": 0.09,
                        "ecd_m": 0.1,
                        "feret_min_m": 0.09,
                        "feret_max_m": 0.13,
                        "orientation_deg": -40.0,
                        "solidity": 0.85,
                        "radius_m": 0.07,
                        "touches_edge": True,
                        "minor_c_m": 0.11,
                        "major_c_m": 0.13,
                        "ht_weight": 0.0,
                    },
                ],
            }
        ],
    }


def _visible_text(html: str) -> str:
    html = re.sub(r"<style.*?</style>", " ", html, flags=re.S)
    text = re.sub(r"<[^>]+>", " ", html)
    return re.sub(r"\s+", " ", text).strip()


def test_tables_convert_units_and_keep_the_chart_range():
    b = sample_bundle()
    u = Units("mm")
    t = curve_table(b, u)
    sizes = [r[0] for r in t.rows]
    # 1.6 mm ... 6.4 m on the grid, but the table keeps the chart's range: 10 mm (below the fines size of
    # 25 mm) to 2000 mm (above the largest sieve size, 1200 mm)
    assert sizes[0] == pytest.approx(12.5) and sizes[-1] == pytest.approx(1600) and sizes == sorted(sizes)
    headers = [c.header for c in t.cols]
    assert headers[:4] == ["Size (mm)", "Measured passing", "90% range: low", "90% range: high"]
    assert "Swebrec (primary)" in headers
    inch = curve_table(b, Units("in"))
    assert inch.cols[0].header == "Size (in)"
    # the same grid sizes, in a range snapped in inches (0.5 to 100 in): one step later at both ends
    assert [r[0] * 25.4 for r in inch.rows] == pytest.approx(sizes[1:] + [1600 * math.sqrt(2)])

    s = sizes_table(b, u)
    assert [r[0] for r in s.rows] == ["P50", "P80", "Mean size"]
    assert s.rows[0][:3] == ["P50", pytest.approx(220), "measured curve"]
    assert s.rows[0][3:] == [pytest.approx(200), pytest.approx(250)] and s.rows[2][3:] == [None, None]
    f = fits_table(b, u)
    assert [r[:3] for r in f.rows] == [["Swebrec", 1, True], ["Rosin-Rammler", 2, False]]  # best fit first
    assert "Median size x50 220 mm" in f.rows[0][3]
    assert f.rows[0][-1] == ""  # the optimiser's own message is not a note
    assert record_summary("sieve", {"sizes_mm": [25, 1200]}) == "2 sieve sizes, 25 to 1200 mm"


def test_csv_tables():
    b = sample_bundle()
    text = project_csv(b, "curve")
    assert text.startswith("\ufeffSize (mm),Measured passing (%)")
    rows = list(csv.reader(io.StringIO(text.lstrip("\ufeff"))))
    i = rows[0].index("Swebrec (primary) (%)")
    assert 0 < float(rows[5][i]) < 100  # percent, not a fraction
    frags = list(csv.reader(io.StringIO(project_csv(b, "fragments").lstrip("\ufeff"))))
    assert frags[1][:3] == ["IMG_001.jpg", "1", "200"] and frags[2][12] == "yes"
    recs = list(csv.reader(io.StringIO(project_csv(b, "records").lstrip("\ufeff"))))
    assert recs[1][4] == "48 t"
    assert recs[2][5].startswith("{")  # JSON text is left as it is
    photos = list(csv.reader(io.StringIO(project_csv(b, "photos").lstrip("\ufeff"))))
    assert photos[1][2] == "2026-12-08 09:05"  # local time (UTC-5)


def test_csv_keeps_formula_like_text_as_text():
    b = sample_bundle()
    b["photos"][0]["filename"] = "=cmd|' /C calc'!A0"
    rows = list(csv.reader(io.StringIO(project_csv(b, "photos").lstrip("\ufeff"))))
    assert rows[1][1] == "'=cmd|' /C calc'!A0"


def test_workbook_has_the_tables_and_a_log_scale_chart(tmp_path):
    data = workbook_bytes(sample_bundle())
    z = zipfile.ZipFile(io.BytesIO(data))
    charts = [n for n in z.namelist() if re.fullmatch(r"xl/charts/chart\d+\.xml", n)]
    assert len(charts) == 1
    xml = z.read(charts[0]).decode()
    assert "<c:scatterChart>" in xml and '<c:logBase val="10"/>' in xml
    assert '<c:roundedCorners val="0"/>' in xml
    assert xml.count("<c:ser>") == 3  # measured, primary model, sieving
    assert "'Grading curve'!$A$2:$A$" in xml

    path = tmp_path / "project.xlsx"
    path.write_bytes(data)
    wb = openpyxl.load_workbook(path)
    assert wb.sheetnames == ["Summary", "Grading curve", "Photos", "Fragments", "Imported data", "Settings"]
    ws = wb["Grading curve"]
    assert ws["A1"].value == "Size (mm)" and ws["B1"].value == "Measured passing"
    assert isinstance(ws["A2"].value, float) and ws["B2"].number_format == "0.0%"
    assert ws["A2"].font.name == "Arial"
    summary = [[c.value for c in row] for row in wb["Summary"].iter_rows()]
    flat = [v for row in summary for v in row if v is not None]
    assert "Fragmentation of project 3480-127" in flat and "Characteristic sizes" in flat
    p50 = next(row for row in summary if row[0] == "P50")
    assert p50[1] == pytest.approx(220)
    frag = wb["Fragments"]
    assert frag.max_row >= 3 and frag["C2"].value == pytest.approx(200)
    rec = wb["Imported data"]
    assert rec["F3"].value == '{"text": "=HYPERLINK(\\"x\\")"}' and rec["F3"].data_type == "s"


def test_svg_chart_is_drawn_on_log_paper():
    ticks = log_ticks(10, 2000)
    assert [v for v, major, _ in ticks if major] == [10, 100, 1000]
    assert [v for v, _, lab in ticks if lab] == [10, 20, 50, 100, 200, 500, 1000, 2000]
    d = ChartData(
        sizes=[10, 20, 50, 100, 200, 500, 1000],
        measured=[None, 0.1, 0.2, 0.4, 0.6, 0.9, None],
        unit="mm",
        x_min=20,
        x_max=500,
        readoffs=[ReadOff("P50", 140, 0.5)],
    )
    svg = grading_svg(d, title="Test")
    assert svg.startswith("<svg") and "Estimated below 20 mm" in svg and "P50 140 mm" in svg
    assert "Size (mm), log scale" in svg


def test_report_snapshot():
    html = render_report(sample_bundle(), {20: "data:image/jpeg;base64,AAAA"})
    assert (
        html.startswith("<!DOCTYPE html>") and "<svg" in html and 'src="data:image/jpeg;base64,AAAA"' in html
    )
    assert "=HYPERLINK" not in html  # imported records are not in the report
    text = _visible_text(html)
    if os.environ.get("GRANULO_UPDATE_SNAPSHOTS") or not SNAPSHOT.exists():
        SNAPSHOT.parent.mkdir(exist_ok=True)
        SNAPSHOT.write_text(text + "\n", encoding="utf-8")
    assert text + "\n" == SNAPSHOT.read_text(encoding="utf-8"), (
        "The report changed: check it, then run with GRANULO_UPDATE_SNAPSHOTS=1 to accept it."
    )


def test_report_without_results():
    b = sample_bundle()
    b["results"] = None
    b["photos"] = []
    text = _visible_text(render_report(b))
    assert "No analysed photos yet" in text and "Provenance" in text


def test_exports_of_an_analysed_project(env, pile_png, tmp_path):
    c = env.client
    b, im = ready_image(env, pile_png, "Ñuñoa 7/2")  # a name that is not a safe file name
    assert c.post(f"/api/v1/images/{im['id']}/analyses", json=CLASSICAL).status_code == 202
    assert env.work() == 1
    _import(c, "sieve.csv", "size (mm),passing (%)\n25,8\n100,30\n300,70\n1000,100\n", b["id"])
    res = c.get(f"/api/v1/projects/{b['id']}/results").json()
    n_frag = res["photos"][0]["n_fragments"]
    base = f"/api/v1/projects/{b['id']}"

    r = c.get(f"{base}/export.xlsx", params={"utc_offset_min": -300})
    assert r.status_code == 200 and r.headers["content-type"].startswith("application/vnd.openxmlformats")
    cd = r.headers["content-disposition"]
    assert 'filename="Nunoa_7_2_granulometry.xlsx"' in cd
    assert "filename*=UTF-8''%C3%91u%C3%B1oa%207_2_granulometry.xlsx" in cd
    z = zipfile.ZipFile(io.BytesIO(r.content))
    chart = z.read("xl/charts/chart1.xml").decode()
    assert (
        '<c:logBase val="10"/>' in chart and chart.count("<c:ser>") == 3
    )  # measured, primary model, sieving
    path = tmp_path / "b.xlsx"
    path.write_bytes(r.content)
    wb = openpyxl.load_workbook(path)
    assert wb["Fragments"].max_row >= 1 + n_frag
    p50 = next(row for row in wb["Summary"].iter_rows(values_only=True) if row[0] == "P50")
    assert abs(p50[1] - 1000 * res["results"]["sizes"]["P50"]["value"]) < 1e-6

    r = c.get(f"{base}/export/fragments.csv")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    rows = list(csv.reader(io.StringIO(r.content.decode("utf-8-sig"))))
    assert rows[0][:3] == ["Photo", "Fragment", "Size (mm)"] and len(rows) == 1 + n_frag
    curve = list(csv.reader(io.StringIO(c.get(f"{base}/export/curve.csv").content.decode("utf-8-sig"))))
    assert any("(primary)" in h for h in curve[0])
    assert c.get(f"{base}/export/nothing.csv").status_code == 422

    r = c.get(f"{base}/export.json")
    data = json.loads(r.content)
    assert data["format"] == "granulo-project-export" and data["project"]["name"] == "Ñuñoa 7/2"
    assert len(data["fragments"][0]["rows"]) == n_frag
    res = data["results"]  # the primary model is the best fit by default
    assert res["primary"] == res["best"] and res["fits"][res["best"]]["rank"] == 1
    assert data["reference"][0]["sizes"] == [0.025, 0.1, 0.3, 1.0]  # SI units
    assert "fragments" not in json.loads(c.get(f"{base}/export.json", params={"fragments": False}).content)

    r = c.get(f"{base}/report", params={"utc_offset_min": 60})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert "content-disposition" not in r.headers
    html = r.text
    assert "Ñuñoa 7/2" in html and "<svg" in html and "data:image/jpeg;base64," in html
    assert "Mean size" in html and "Times in</dt><dd>UTC+1" in html
    assert "attachment" in c.get(f"{base}/report", params={"download": True}).headers["content-disposition"]


def test_exports_of_a_project_without_results(env):
    c = env.client
    b = c.post("/api/v1/projects", json={"name": "Empty"}).json()
    base = f"/api/v1/projects/{b['id']}"
    assert c.get(f"{base}/export.xlsx").status_code == 200
    assert "No analysed photos yet" in c.get(f"{base}/report").text
    rows = list(csv.reader(io.StringIO(c.get(f"{base}/export/curve.csv").content.decode("utf-8-sig"))))
    assert rows == [["Size (mm)", "Measured passing (%)"]]
    assert json.loads(c.get(f"{base}/export.json").content)["results"] is None
    assert c.get("/api/v1/projects/999/report").status_code == 404
