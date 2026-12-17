from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from granulo import segment as base
from granulo import segment_cellpose as custom
from granulo.pipeline import EditError, PipelineError, apply_edits, segment
from granulo.segment import VOID, Engine, EngineError, SegmentationResult, get_engine, list_engines
from granulo.settings import Settings


class FakeRunner(Engine):
    """Stands in for Cellpose: takes a weights path and records the parameters it ran with."""

    name = "fake-runner"
    label = "Fake runner"
    model_param = "weights"
    default_params = {"weights": "", "zoom": 1.0, "min_fragment_px": 12}
    seen: list[dict] = []

    def segment(self, rgb, roi_mask, k_map, params=None, progress=None):
        p = self.params(params)
        FakeRunner.seen.append(p)
        lab = np.zeros(roi_mask.shape, np.uint32)
        lab[2:8, 2:8] = 1
        return SegmentationResult(labels=lab, engine=self.name, params=p)


@pytest.fixture
def models(tmp_path, monkeypatch):
    monkeypatch.setattr(custom, "ROOT", tmp_path / "custom")
    monkeypatch.setitem(base._REGISTRY, FakeRunner.name, FakeRunner())
    FakeRunner.seen = []
    weights = tmp_path / "trained.pt"
    weights.write_bytes(b"weights v1")
    return tmp_path, weights


def _run(engine, params=None):
    return engine.segment(np.zeros((10, 10, 3), np.uint8), np.ones((10, 10), bool), np.ones((10, 10)), params)


def test_registered_model_is_listed_and_runs_with_its_own_weights(models):
    tmp, weights = models
    custom.register_model(
        weights,
        "bucket-a",
        "Bucket photos, site A",
        engine="fake-runner",
        photo_type="bucket",
        params={"zoom": 2.0},
        training={"images": 40},
    )
    folder = tmp / "custom" / "bucket-a"
    card = json.loads((folder / "model.json").read_text(encoding="utf-8"))
    assert card["weights"] == "trained.pt" and (folder / "trained.pt").read_bytes() == b"weights v1"
    assert card["sha256"] == hashlib.sha256(b"weights v1").hexdigest()
    assert card["params"] == {"zoom": 2.0} and card["training"] == {"images": 40} and card["created"]

    listed = {e["name"]: e for e in list_engines()}
    e = listed["custom:bucket-a"]
    assert (
        e["available"]
        and e["custom"]
        and e["photo_type"] == "bucket"
        and e["label"] == "Bucket photos, site A"
    )
    assert "Trained on bucket photos" in e["description"] and e["details"]["sha256"] == card["sha256"]
    assert e["default_params"]["zoom"] == 2.0 and not listed["hybrid"]["custom"]

    eng = get_engine("custom:bucket-a")
    res = _run(eng, {"zoom": 3.0, "weights": "somewhere-else.pt"})
    p = FakeRunner.seen[-1]
    assert p["weights"] == str(folder / "trained.pt")  # the card decides which weights run
    assert p["zoom"] == 3.0  # a run can still override the card's settings
    assert (
        res.engine == "custom:bucket-a"
        and res.model_sha == card["sha256"]
        and res.meta["model"] == "bucket-a"
    )
    assert eng.model_key({}) == eng.model_sha({}) == card["sha256"]


def test_altered_weights_are_refused(models):
    tmp, weights = models
    custom.register_model(weights, "m1", "Model 1", engine="fake-runner")
    (tmp / "custom" / "m1" / "trained.pt").write_bytes(b"weights v2, retrained but not registered")
    with pytest.raises(EngineError, match="Register the model again"):
        _run(get_engine("custom:m1"))
    assert not FakeRunner.seen

    # through the pipeline the job fails with the same message
    st = Settings.model_validate({"segmentation": {"engine": "custom:m1"}})
    prep = SimpleNamespace(
        rgb=np.zeros((10, 10, 3), np.uint8), roi=np.ones((10, 10), bool), k_map=np.ones((10, 10))
    )
    with pytest.raises(PipelineError, match="Register the model again"):
        segment(prep, st)


def test_unusable_cards_are_listed_with_the_reason(models):
    tmp, _ = models
    root = tmp / "custom"
    cards = {
        "broken": {"label": "Broken"},
        "gone": {"label": "Gone", "engine": "fake-runner", "weights": "gone.pt", "sha256": "0" * 64},
        "sneaky": {
            "label": "Sneaky",
            "engine": "fake-runner",
            "weights": "../../secret.pt",
            "sha256": "0" * 64,
        },
        "future": {"label": "Future", "engine": "yolo-9", "weights": "w.pt", "sha256": "0" * 64},
    }
    for name, card in cards.items():
        (root / name).mkdir(parents=True)
        (root / name / "model.json").write_text(json.dumps(card), encoding="utf-8")
    (root / "garbled").mkdir()
    (root / "garbled" / "model.json").write_text("{not json", encoding="utf-8")
    (root / "no-card").mkdir()  # folders without model.json are not models

    listed = {e["name"]: e for e in list_engines() if e["custom"]}
    assert sorted(listed) == [f"custom:{n}" for n in ("broken", "future", "garbled", "gone", "sneaky")]
    reason = {
        n.removeprefix("custom:"): e["unavailable_reason"] for n, e in listed.items() if not e["available"]
    }
    assert "model.json is not valid" in reason["broken"] and "model.json is not valid" in reason["garbled"]
    assert "gone.pt" in reason["gone"] and "weights" in reason["sneaky"] and "yolo-9" in reason["future"]
    for name in ("custom:nothing-here", "custom:../outside", "custom:gone/x"):
        with pytest.raises(KeyError):
            get_engine(name)


def test_register_checks_its_input(models):
    tmp, weights = models
    with pytest.raises(ValueError, match="lower-case"):
        custom.register_model(weights, "Bad Name", "x", engine="fake-runner")
    with pytest.raises(ValueError, match="can run on"):
        custom.register_model(weights, "ok", "x", engine="classical")
    with pytest.raises(FileNotFoundError):
        custom.register_model(tmp / "nope.pt", "ok", "x", engine="fake-runner")
    custom.register_model(weights, "ok", "First", engine="fake-runner")
    with pytest.raises(FileExistsError):
        custom.register_model(weights, "ok", "x", engine="fake-runner")
    better = tmp / "better.pt"
    better.write_bytes(b"weights v3")
    eng = custom.register_model(better, "ok", "Better", engine="fake-runner", replace=True)
    assert eng.card.weights == "better.pt" and eng.label == "Better"
    assert not (tmp / "custom" / "ok" / "trained.pt").exists()  # the replaced weights are removed


def test_builtin_engines_report_their_model():
    classical = get_engine("classical")
    assert classical.model_param is None and classical.model_key({}) == classical.model_sha({}) == ""
    hybrid = get_engine("hybrid")
    assert hybrid.model_param == "model_id"
    assert hybrid.model_key(hybrid.params()).startswith("facebook/sam2.1-hiera-small")
    assert get_engine("cellpose").model_key({"model": "cpsam_v2"}).startswith("cpsam_v2:")


@pytest.fixture()
def scene():
    labels = np.zeros((60, 80), np.uint32)
    labels[10:30, 10:30] = 1  # A
    labels[10:30, 30:32] = VOID  # dark gap between A and B
    labels[10:30, 32:52] = 2  # B
    labels[35:55, 10:70] = 3  # C, a wide slab
    labels[0:5, 72:80] = 4  # D, far from the others
    roi = np.ones(labels.shape, bool)
    return labels, roi


def ids(labels: np.ndarray) -> set[int]:
    return {int(v) for v in np.unique(labels) if v not in (0, VOID)}


def test_delete_makes_fragments_unresolved(scene):
    labels, roi = scene
    out = apply_edits(labels, roi, [{"op": "delete", "ids": [1, 4]}])
    assert ids(out) == {2, 3}
    assert (out[10:30, 10:30] == 0).all()
    assert (labels[10:30, 10:30] == 1).all()  # the input is not changed


def test_unknown_fragment_is_refused(scene):
    labels, roi = scene
    with pytest.raises(EditError, match="not in this detection"):
        apply_edits(labels, roi, [{"op": "delete", "ids": [99]}])


def test_merge_fills_the_gap_between_touching_fragments(scene):
    labels, roi = scene
    out = apply_edits(labels, roi, [{"op": "merge", "ids": [2, 1]}])
    assert ids(out) == {1, 3, 4}
    # A, the gap and B are one rock now (closing leaves a small notch where the gap meets the outer edge)
    assert (out[12:28, 10:52] == 1).all()
    n, _ = cv2.connectedComponents((out == 1).astype(np.uint8), connectivity=4)
    assert n - 1 == 1


def test_merge_refuses_fragments_that_do_not_touch(scene):
    labels, roi = scene
    with pytest.raises(EditError, match="touch"):
        apply_edits(labels, roi, [{"op": "merge", "ids": [1, 4]}])
    with pytest.raises(EditError, match="at least two"):
        apply_edits(labels, roi, [{"op": "merge", "ids": [1, 1]}])


def test_split_cuts_a_fragment_from_edge_to_edge(scene):
    labels, roi = scene
    out = apply_edits(labels, roi, [{"op": "split", "line": [[40, 32], [40, 58]]}])
    assert ids(out) == {1, 2, 3, 4, 5}
    left, right = out[45, 20], out[45, 60]
    assert {int(left), int(right)} == {3, 5}
    assert out[45, 40] == VOID  # the cut is a gap
    assert (out[35:55, 10:39] == left).all() and (out[35:55, 42:70] == right).all()


def test_split_needs_a_line_across(scene):
    labels, roi = scene
    with pytest.raises(EditError, match="from one edge to the other"):
        apply_edits(labels, roi, [{"op": "split", "line": [[40, 32], [40, 45]]}])


def test_split_uses_photo_coordinates(scene):
    """Points come in photo pixels; the label map is the working copy at half size."""
    labels, roi = scene
    out = apply_edits(labels, roi, [{"op": "split", "line": [[80, 64], [80, 116]]}], s=0.5)
    assert {int(out[45, 20]), int(out[45, 60])} == {3, 5}


def test_add_outlines_a_missed_rock(scene):
    labels, roi = scene
    out = apply_edits(labels, roi, [{"op": "add", "polygon": [[10, 0], [30, 0], [30, 8], [10, 8]]}])
    assert ids(out) == {1, 2, 3, 4, 5}
    assert (out[1:8, 11:30] == 5).all()


def test_add_redraws_over_other_outlines(scene):
    """The new outline wins; a fragment it cuts in two keeps its larger piece."""
    labels, roi = scene
    out = apply_edits(labels, roi, [{"op": "add", "polygon": [[36, 5], [46, 5], [46, 35], [36, 35]]}])
    assert (out[10:30, 37:46] == 5).all()
    assert (out[10:30, 47:52] == 2).all()  # B keeps its right part
    assert (out[10:30, 32:36] == 0).all()  # its smaller left part becomes unresolved
    assert (out[10:30, 10:30] == 1).all()  # A is untouched


def test_add_stays_inside_the_analysis_area(scene):
    labels, roi = scene
    roi[:, 60:] = False
    with pytest.raises(EditError, match="outside the analysis area"):
        apply_edits(labels, roi, [{"op": "add", "polygon": [[62, 0], [70, 0], [70, 8], [62, 8]]}])


def test_ops_apply_in_order(scene):
    labels, roi = scene
    out = apply_edits(
        labels,
        roi,
        [
            {"op": "merge", "ids": [1, 2]},
            {"op": "split", "line": [[31, 5], [31, 35]]},
            {"op": "delete", "ids": [4]},
        ],
    )
    assert ids(out) == {1, 3, 5}
