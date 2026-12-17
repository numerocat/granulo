from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import pytest
from fastapi.testclient import TestClient

from granulo import settings as settings_mod
from granulo.api import create_app
from granulo.db import dispose_engine, get_engine
from granulo.synth import make_pile
from granulo.worker import run_worker

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(settings_mod, "DEFAULTS_FILE", tmp_path / "config" / "defaults.toml")
    db_url = f"sqlite:///{(tmp_path / 'granulo.db').as_posix()}"
    app = create_app(db_url=db_url, data_dir=tmp_path / "data", frontend_dir=None)
    with TestClient(app) as client:
        ns = SimpleNamespace(client=client, app=app, db_url=db_url, storage=app.state.storage, tmp=tmp_path)
        ns.engine = get_engine(db_url)
        ns.work = lambda: run_worker(once=True, db_url=db_url, storage=ns.storage, poll_s=0.01)
        yield ns
    dispose_engine(db_url)


@pytest.fixture(scope="session")
def pile():
    """Small synthetic muckpile with two magenta scale balls (D = 0.25 m) and a known PSD."""
    return make_pile(900, 675, k_top=110, k_bottom=420, seed=3)


@pytest.fixture(scope="session")
def pile_png(pile) -> bytes:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(pile.rgb, cv2.COLOR_RGB2BGR))
    assert ok
    return buf.tobytes()


def new_project(client, name="B-101", **kw) -> dict:
    r = client.post("/api/v1/projects", json={"name": name, **kw})
    assert r.status_code == 201, r.text
    return r.json()


def upload(client, project_id: int, *files: tuple[str, bytes, str], **params) -> dict:
    r = client.post(
        f"/api/v1/projects/{project_id}/images", files=[("files", f) for f in files], params=params
    )
    assert r.status_code == 201, r.text
    return r.json()


def ready_image(env, pile_png, name="B-101") -> tuple[dict, dict]:
    """Project + uploaded synthetic photo with its scale balls detected."""
    b = new_project(env.client, name)
    im = upload(env.client, b["id"], ("pile.png", pile_png, "image/png"))["images"][0]
    r = env.client.post(f"/api/v1/images/{im['id']}/scale-refs/detect", json={"kind": "sphere"})
    assert r.status_code == 200 and r.json()["found"] == 2, r.text
    return b, im


CLASSICAL = {"settings": {"segmentation": {"engine": "classical"}}}
