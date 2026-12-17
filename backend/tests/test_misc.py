from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

import cv2
import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlmodel import SQLModel
from typer.testing import CliRunner

from granulo import settings as settings_mod
from granulo.cli import app
from granulo.db import dispose_engine, get_engine, init_db
from granulo.synth import make_pile


@pytest.mark.parametrize("balls", [True, False])
def test_analyze_needs_nothing_but_a_photo(tmp_path, monkeypatch, balls):
    monkeypatch.setattr(settings_mod, "DEFAULTS_FILE", tmp_path / "none.toml")
    pile = make_pile(900, 675, k_top=110, k_bottom=420, seed=3)
    rgb = pile.rgb.copy()
    if not balls:
        rgb[cv2.dilate(pile.sphere_mask().astype("uint8"), None, iterations=9) > 0] = 110
    photo = tmp_path / "pile.png"
    cv2.imwrite(str(photo), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    out = tmp_path / "results"
    r = CliRunner().invoke(app, ["analyze", str(photo), "--engine", "classical", "--out", str(out)])
    assert r.exit_code == 0, r.output
    assert ("Found 2 scale reference(s)" in r.output) == balls
    assert ("using the default scale" in r.output) != balls
    for line in ("P50", "P80", "Mean size", "Fines"):
        assert line in r.output
    res = json.loads((out / "results.json").read_text())["results"]
    assert set(res["sizes"]) == {"P50", "P80"} and res["mean"]["value"] > 0
    assert (out / "grading-curve.svg").read_text(encoding="utf-8").startswith("<svg")
    assert (out / "overlay.jpg").stat().st_size > 0 and (out / "curve.csv").exists()


def test_migrations_match_the_tables(tmp_path):
    # a schema change needs a migration: alembic must find nothing left to do
    url = f"sqlite:///{(tmp_path / 'm.db').as_posix()}"
    try:
        init_db(url)
        with get_engine(url).connect() as conn:
            diff = compare_metadata(MigrationContext.configure(conn), SQLModel.metadata)
        assert diff == []
    finally:
        dispose_engine(url)


ROOT = Path(__file__).resolve().parents[2]


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def test_requirements_match_the_lock():
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked: dict[str, set[str]] = {}
    for p in lock["package"]:
        locked.setdefault(_norm(p["name"]), set()).add(p["version"])
    req = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    pins = [re.match(r"([A-Za-z0-9_.\-]+)==([^\s;]+)", ln) for ln in req]
    pins = [m for m in pins if m]
    assert len(pins) > 50
    stale = [m.group(0) for m in pins if m.group(2) not in locked.get(_norm(m.group(1)), set())]
    assert not stale, f"requirements.txt is out of date ({stale[:5]}): run scripts/make_requirements.py"
    assert "--extra-index-url https://download.pytorch.org/whl/cpu" in req
    assert "-e ." in req
