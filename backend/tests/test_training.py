from __future__ import annotations

import importlib.util
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from sqlmodel import Session
from typer.testing import CliRunner

from granulo import segment_cellpose as custom
from granulo import settings as paths
from granulo.cli import app as cli_app
from granulo.imaging import encode_png
from granulo.training import (
    EXPORT_FORMAT,
    FRAGMENT,
    DatasetError,
    SizeCurve,
    evaluate,
    export_dataset,
    iou_matrix,
    ks_distance,
    match,
    prepare_tiles,
    read_dataset,
    read_png,
    read_run,
    register_run,
    report_markdown,
    resolve_model,
    size_errors,
    split_units,
    tile_origins,
    tile_scale,
    zip_tiles,
)

from .conftest import CLASSICAL, ready_image

TRAINING = Path(__file__).resolve().parents[2] / "training"
QUIET = {"log": lambda _m: None}


def grid(h: int, w: int, cell: int = 20, gap: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Square fragments on a grid, dark gaps between them: (masks 1...N, regions)."""
    masks = np.zeros((h, w), np.uint16)
    n = 0
    for y in range(0, h - cell + 1, cell):
        for x in range(0, w - cell + 1, cell):
            n += 1
            masks[y : y + cell - gap, x : x + cell - gap] = n
    regions = np.where(masks > 0, 3, 2).astype(np.uint8)
    return masks, regions


def write_export(root: Path, photos: list[dict]) -> Path:
    items = []
    for i, ph in enumerate(photos, start=1):
        masks, regions = ph["masks"], ph["regions"]
        stem = f"b{ph.get('project', 1)}-p{i}-photo"
        files = {
            "image": f"images/{stem}.png",
            "masks": f"masks/{stem}_masks.png",
            "regions": f"regions/{stem}_regions.png",
        }
        rgb = np.where(masks[..., None] > 0, 160, 30).astype(np.uint8).repeat(3, axis=2)
        for key, arr in (("image", rgb), ("masks", masks), ("regions", regions)):
            (root / files[key]).parent.mkdir(parents=True, exist_ok=True)
            (root / files[key]).write_bytes(encode_png(arr))
        items.append(
            {
                "stem": stem,
                **files,
                "project_id": ph.get("project", 1),
                "photo_sha256": f"{i:064x}",
                "scale_field": ph.get("field", {"a": 400.0, "bx": 0.0, "by": 0.5}),
                "working_scale": ph.get("s", 1.0),
                "fragments": int(masks.max()),
            }
        )
    root.mkdir(parents=True, exist_ok=True)
    (root / "dataset.json").write_text(
        json.dumps({"format": EXPORT_FORMAT, "format_version": 1, "items": items})
    )
    return root


def test_tile_origins_cover_the_image():
    assert tile_origins(200, 256) == [0]
    assert tile_origins(512, 256) == [0, 256]
    o = tile_origins(900, 256)
    assert o[0] == 0 and o[-1] == 900 - 256 and len(o) == 4
    assert all(b - a <= 256 for a, b in zip(o, o[1:], strict=False))


def test_split_is_by_unit_and_seeded():
    units = [f"u{i}" for i in range(10)]
    v = split_units(units, 0.2, seed=0)
    assert len(v) == 2 and v == split_units(list(reversed(units)), 0.2, seed=0)
    assert split_units(["only"], 0.5, 0) == set() and split_units(units, 0, 0) == set()
    assert len(split_units(["a", "b"], 0.9, 0)) == 1  # never every unit


def test_tile_scale_matches_the_original_field():
    field, s, zoom, x0, y0 = {"a": 400.0, "bx": 0.1, "by": 0.5}, 0.5, 2.0, 300, 120
    a_t, bx_t, by_t = tile_scale(field, s, zoom, x0, y0)
    for u, v in [(0, 0), (17, 250), (255, 9)]:
        X, Y = (x0 + u) / (zoom * s), (y0 + v) / (zoom * s)  # original pixel of the tile pixel
        k_orig = field["a"] + field["bx"] * X + field["by"] * Y
        assert a_t + bx_t * u + by_t * v == pytest.approx(k_orig * s * zoom)


def test_prepare_tiles_splits_by_photo_and_filters(tmp_path):
    photos = []
    for i in range(4):
        masks, regions = grid(512, 768)
        if i == 0:
            regions[:, :200] = 0  # left part outside the analysis area
            masks[:, :200] = 0
        if i == 1:
            hide = (np.arange(768) >= 512)[None, :] & (masks > 0)  # right third: rock nobody outlined
            regions[hide] = 1
            masks[hide] = 0
        photos.append({"masks": masks, "regions": regions, "project": 1 + i // 2})
    exp = write_export(tmp_path / "export", photos)
    out = tmp_path / "tiles"
    doc = prepare_tiles(exp, out, tile=256, val=0.5, **QUIET)

    by_split = {s: {t["photo"] for t in doc["tiles"] if t["split"] == s} for s in ("train", "val")}
    assert by_split["train"] and by_split["val"] and not by_split["train"] & by_split["val"]
    assert doc["skipped"]["outside_area"] == 2  # photo 0: the tiles that are mostly outside
    assert doc["skipped"]["rock_not_outlined"] == 2  # photo 1: the right-hand column of tiles
    assert doc["counts"]["train"]["tiles"] + doc["counts"]["val"]["tiles"] == len(doc["tiles"]) == 4 * 6 - 4
    p1 = [t for t in doc["tiles"] if t["photo"] == "b1-p1-photo"]
    assert sorted({t["x0"] for t in p1}) == [256, 512]  # the tiles at x = 0 are mostly outside the area
    m = read_png(out / p1[0]["masks"])
    assert m.dtype == np.uint16 and len(np.unique(m)) == int(m.max()) + 1

    # by project: both photos of a project land on the same side
    doc2 = prepare_tiles(exp, tmp_path / "tiles2", tile=256, val=0.5, split_by="project", **QUIET)
    sides = {}
    for t in doc2["tiles"]:
        sides.setdefault(t["project_id"], set()).add(t["split"])
    assert all(len(v) == 1 for v in sides.values()) and len(sides) == 2


def test_prepare_tiles_zoom_blacks_out_and_warns(tmp_path):
    masks, regions = grid(300, 300, cell=150, gap=6)  # 4 big fragments
    regions[:, :20] = 0
    masks[:, :20] = 0
    exp = write_export(tmp_path / "export", [{"masks": masks, "regions": regions}])
    doc = prepare_tiles(
        exp, tmp_path / "t", tile=256, zoom=2.0, min_area=0.8, min_fragments=1, val=0, **QUIET
    )
    assert all(t["width"] == t["height"] == 256 for t in doc["tiles"])
    first = next(t for t in doc["tiles"] if t["x0"] == 0)
    img = read_png(tmp_path / "t" / first["image"])
    assert (img[:, :40] == 0).all()  # outside the analysis area, after the x2 zoom
    assert any("--zoom 0.5" in w for w in doc["warnings"])  # fragments ~ 290 px across
    with pytest.raises(DatasetError, match="at least 256"):
        prepare_tiles(exp, tmp_path / "t3", tile=128, **QUIET)
    (tmp_path / "busy").mkdir()
    (tmp_path / "busy" / "x.txt").write_text("x")
    with pytest.raises(DatasetError, match="not empty"):
        prepare_tiles(exp, tmp_path / "busy", **QUIET)


def test_matching_and_scores():
    gt, _ = grid(100, 100, cell=25, gap=5)  # 16 fragments
    m = match(gt, gt)
    assert (m.tp, m.fp, m.fn, m.ap, m.f1) == (16, 0, 0, 1.0, 1.0) and m.mean_iou == pytest.approx(1.0)
    pred = gt.copy()
    pred[pred == 16] = 0  # one missed
    pred[90:100, 90:100] = 17  # one invented
    m = match(gt, pred)
    assert (m.tp, m.fp, m.fn) == (15, 1, 1)
    assert m.ap == pytest.approx(15 / 17) and m.precision == pytest.approx(15 / 16)
    shifted = np.roll(gt, 12, axis=1)  # each prediction now overlaps its fragment by less than half
    assert match(gt, shifted).tp == 0
    assert iou_matrix(gt, np.zeros_like(gt)).shape == (16, 0)
    empty = match(np.zeros((5, 5), np.uint16), np.zeros((5, 5), np.uint16))
    assert (empty.tp, empty.fp, empty.fn, empty.ap) == (0, 0, 0, 1.0)


def test_size_curves():
    a = SizeCurve()
    a.add(np.array([0.1, 0.2, 0.4]), np.array([1.0, 1.0, 2.0]))  # half the area is the 0.4 m fragment
    assert a.quantile(0.5) == pytest.approx(0.2)
    assert ks_distance(a, a) == 0.0
    b = SizeCurve()
    b.add(np.array([0.1, 0.2, 0.4]) * 2, np.array([1.0, 1.0, 2.0]))
    e = size_errors(a, b)
    assert e["p50_error"] == pytest.approx(1.0) and e["ks"] == pytest.approx(0.5)
    assert size_errors(a, SizeCurve())["p50_predicted_m"] is None


def _tile_set(tmp_path: Path) -> Path:
    masks, regions = grid(512, 512, cell=32, gap=6)
    exp = write_export(
        tmp_path / "export", [{"masks": masks, "regions": regions}, {"masks": masks, "regions": regions}]
    )
    out = tmp_path / "tiles"
    prepare_tiles(exp, out, tile=256, val=0.5, **QUIET)
    return out


def test_evaluate_scores_predicted_masks(tmp_path):
    tiles = _tile_set(tmp_path)
    info = json.loads((tiles / "tiles.json").read_text())
    val = [t for t in info["tiles"] if t["split"] == "val"]
    perfect, coarse = tmp_path / "perfect", tmp_path / "coarse"
    for t in val:
        gt = read_png(tiles / t["masks"])
        stem = Path(t["image"]).stem
        (perfect / f"{stem}_pred.png").parent.mkdir(exist_ok=True)
        (perfect / f"{stem}_pred.png").write_bytes(encode_png(gt))
        merged = gt.copy()
        merged[:, :128][merged[:, :128] > 0] = 1  # the left half merged into one fragment
        (coarse / f"{stem}_pred.png").parent.mkdir(exist_ok=True)
        (coarse / f"{stem}_pred.png").write_bytes(encode_png(merged))
    doc = evaluate(tiles, pred_dirs=[perfect, coarse], **QUIET)
    r = {x["model"]: x for x in doc["results"]}
    assert r["perfect"]["ap"] == 1.0 and r["perfect"]["p50_error"] == pytest.approx(0.0)
    assert r["perfect"]["ks"] == pytest.approx(0.0)
    assert r["coarse"]["ap"] < 0.7 and r["coarse"]["p80_error"] > 0.5
    assert (tiles / "evaluation" / "evaluation.json").is_file()
    md = (tiles / "evaluation" / "evaluation.md").read_text(encoding="utf-8")
    assert md.index("| perfect |") < md.index("| coarse |")  # best first
    assert "P50 error" in report_markdown(doc)
    with pytest.raises(DatasetError, match="missing"):
        evaluate(tiles, pred_dirs=[tmp_path / "nothing"], **QUIET)
    with pytest.raises(DatasetError, match="no train tiles|no val tiles|has no"):
        evaluate(tiles, pred_dirs=[perfect], split="nope", **QUIET)


def test_resolve_model_specs(tmp_path):
    assert resolve_model("cpsam_v2").weights == "cpsam_v2"
    w = tmp_path / "w.pth"
    w.write_bytes(b"x")
    assert (resolve_model(str(w)).label, resolve_model(str(w)).weights) == ("w", str(w))
    with pytest.raises(DatasetError, match="no model file"):
        resolve_model(str(tmp_path / "missing.pth"))


def _run(tmp_path: Path, **extra) -> Path:
    run = tmp_path / "runs" / "site-a"
    run.mkdir(parents=True)
    (run / "site-a.pth").write_bytes(b"trained weights")
    record = {
        "format": "granulo-training-run",
        "format_version": 1,
        "name": "site-a",
        "weights": "site-a.pth",
        "weights_sha256": custom.file_sha256(run / "site-a.pth"),
        "engine": "cellpose",
        "base_model": "cpsam_v2",
        "epochs": 100,
        "tiles": {"train": 40, "val": 10, "zoom": 0.5, "photos": {"train": 8, "val": 2}},
        "train_losses": [0.9, 0.5, 0.3],
        "test_losses": {"0": 0.8, "10": 0.4},
        **extra,
    }
    (run / "run.json").write_text(json.dumps(record))
    return run


def test_register_a_training_run(tmp_path, monkeypatch):
    monkeypatch.setattr(custom, "ROOT", tmp_path / "custom")
    run = _run(tmp_path)
    eng = register_run(run, label="Site A", photo_type="handheld")
    card = json.loads((tmp_path / "custom" / "site-a" / "model.json").read_text())
    assert eng.name == "custom:site-a" and card["label"] == "Site A" and card["params"] == {"zoom": 0.5}
    assert card["training"]["final_train_loss"] == 0.3 and card["training"]["final_test_loss"] == 0.4
    assert card["description"].startswith(
        "Fine-tuned from cpsam_v2 for 100 epochs on 40 tiles from 10 photos"
    )
    assert (tmp_path / "custom" / "site-a" / "site-a.pth").read_bytes() == b"trained weights"
    with pytest.raises(FileExistsError):
        register_run(run)
    (run / "site-a.pth").write_bytes(b"something else")
    with pytest.raises(DatasetError, match="SHA-256"):
        read_run(run)


def test_tile_loader_and_zip(tmp_path):
    tiles = _tile_set(tmp_path)
    spec = importlib.util.spec_from_file_location("cellpose_train", TRAINING / "cellpose_train.py")
    ct = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ct)
    imgs, masks, names = ct.load_tiles(tiles, "train")
    assert imgs and imgs[0].shape == (256, 256, 3) and imgs[0].dtype == np.uint8
    assert masks[0].dtype == np.uint16 and masks[0].max() > 0 and len(names) == len(imgs)
    assert len(ct.load_tiles(tiles, "train", limit=1)[0]) == 1

    (tiles / "evaluation").mkdir(exist_ok=True)
    (tiles / "evaluation" / "evaluation.json").write_text("{}")
    zip_tiles(tiles, tmp_path / "tiles.zip")
    names = zipfile.ZipFile(tmp_path / "tiles.zip").namelist()
    assert "tiles.json" in names and any(n.startswith("train/") for n in names)
    assert not any(n.startswith("evaluation/") for n in names)


def _analysed(env, pile_png, name="B-7"):
    c = env.client
    b, im = ready_image(env, pile_png, name)
    a = c.post(f"/api/v1/images/{im['id']}/analyses", json=CLASSICAL).json()
    assert env.work() == 1
    return b, im, c.get(f"/api/v1/analyses/{a['id']}").json()


def test_export_writes_masks_regions_and_coco(env, pile_png, tmp_path):
    b, im, a = _analysed(env, pile_png)
    out = tmp_path / "export"
    with Session(env.engine) as s:
        d = export_dataset(s, env.storage, out, log=lambda _m: None)
    assert d == read_dataset(out)
    [it] = d["items"]
    assert (it["project"], it["photo"], it["analysis_id"], it["edit_revisions"]) == (
        "B-7",
        "pile.png",
        a["id"],
        0,
    )
    assert it["stem"] == f"b{b['id']}-p{im['id']}-pile" and it["engine"] == "classical"

    rgb = read_png(out / it["image"], cv2.IMREAD_COLOR)
    masks = read_png(out / it["masks"])
    regions = read_png(out / it["regions"])
    assert rgb.shape[:2] == masks.shape == regions.shape == (it["height"], it["width"]) == (675, 900)
    assert masks.dtype == np.uint16 and int(masks.max()) == it["fragments"] == a["n_fragments"]
    assert len(np.unique(masks)) == it["fragments"] + 1  # numbered 1...N without gaps
    assert set(np.unique(regions)) <= {0, 1, 2, 3}
    assert np.array_equal(masks > 0, regions == FRAGMENT)
    assert 0 < it["outlined_fraction"] <= 1 and it["working_scale"] == 1.0
    assert {"a", "bx", "by"} <= set(it["scale_field"])

    coco = json.loads((out / "annotations.coco.json").read_text(encoding="utf-8"))
    assert len(coco["images"]) == 1 and len(coco["annotations"]) == it["fragments"]
    ann = coco["annotations"][0]
    assert ann["category_id"] == 1 and len(ann["segmentation"][0]) >= 6 and ann["area"] > 0

    # tiles from the export: every kept tile has its rock outlined and lies inside the analysis area
    doc = prepare_tiles(out, tmp_path / "tiles", tile=256, min_outlined=0.0, val=0, log=lambda _m: None)
    assert doc["counts"]["train"]["tiles"] > 0 and doc["counts"]["val"]["tiles"] == 0
    assert any("No validation tiles" in w for w in doc["warnings"])
    t = doc["tiles"][0]
    tm = read_png(tmp_path / "tiles" / t["masks"])
    assert tm.shape == (256, 256) and int(tm.max()) == t["fragments"] >= 5


def test_export_follows_edits_and_filters(env, pile_png, tmp_path):
    c = env.client
    _analysed(env, pile_png, "B-7")
    b2, _, a2 = _analysed(env, pile_png, "B-8")
    gone = [f["id"] for f in c.get(f"/api/v1/analyses/{a2['id']}/fragments").json()["items"][:3]]
    r = c.post(f"/api/v1/analyses/{a2['id']}/edits", json={"ops": [{"op": "delete", "ids": gone}]})
    assert r.status_code == 201, r.text

    with Session(env.engine) as s:
        d = export_dataset(
            s, env.storage, tmp_path / "edited", edited_only=True, coco=False, log=lambda _m: None
        )
        [it] = d["items"]
        assert (it["project"], it["edit_revisions"], it["fragments"]) == ("B-8", 1, a2["n_fragments"] - 3)
        assert not (tmp_path / "edited" / "annotations.coco.json").exists()

        by_number = export_dataset(
            s, env.storage, tmp_path / "one", projects=[str(b2["id"])], log=lambda _m: None
        )
        assert [i["project"] for i in by_number["items"]] == ["B-8"]
        with pytest.raises(DatasetError, match="No project named"):
            export_dataset(s, env.storage, tmp_path / "x", projects=["nope"], log=lambda _m: None)
        foreign = tmp_path / "foreign"
        foreign.mkdir()
        (foreign / "notes.txt").write_text("mine")
        with pytest.raises(DatasetError, match="not empty"):
            export_dataset(s, env.storage, foreign, log=lambda _m: None)
        # a second export into the same folder replaces the first
        again = export_dataset(s, env.storage, tmp_path / "one", log=lambda _m: None)
        assert len(again["items"]) == 2


def test_export_dataset_command(env, pile_png, tmp_path, monkeypatch):
    _analysed(env, pile_png)
    monkeypatch.setenv("GRANULO_DB_URL", env.db_url)
    monkeypatch.setattr(paths, "DATA_DIR", env.storage.root)
    out = tmp_path / "cli-export"
    r = CliRunner().invoke(cli_app, ["export-dataset", "--out", str(out)])
    assert r.exit_code == 0, r.output
    assert "Exported 1 photo (" in r.output and "nobody edited" in r.output
    assert len(read_dataset(out)["items"]) == 1
    r = CliRunner().invoke(cli_app, ["export-dataset", "--out", str(tmp_path / "e2"), "--edited-only"])
    assert r.exit_code == 1 and "no analysed photos with edited outlines" in r.output
