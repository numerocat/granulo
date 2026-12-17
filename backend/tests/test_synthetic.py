"""End-to-end accuracy on synthetic muckpiles with a known size distribution."""

from __future__ import annotations

import numpy as np
import pytest

from granulo.pipeline import measure, prepare, segment
from granulo.psd import compute_results, passing_at
from granulo.scale import detect_spheres, sphere_ref
from granulo.segment import VOID, remove_small
from granulo.settings import Settings
from granulo.synth import make_pile

SEEDS = (0, 1, 2)


@pytest.fixture(scope="module")
def piles():
    return [make_pile(1600, 1200, seed=s) for s in SEEDS]


def _gt_measure(pile, st):
    roi = ~pile.sphere_mask()
    k = pile.k_map()
    gt, _ = remove_small(pile.labels, st.segmentation.min_fragment_px)
    return measure(gt, roi, k, st), roi, k


def _solid_m2(pile, roi, k):
    return float((1.0 / k.astype(np.float64) ** 2)[roi & (pile.labels != VOID)].sum())


def test_scale_balls_are_found_and_accurate(piles):
    for pile in piles:
        cands = detect_spheres(pile.rgb, "magenta", max_count=4)
        assert len(cands) == 2
        for c in cands:
            k_true = pile.k_top + (pile.k_bottom - pile.k_top) * c.cy / (pile.labels.shape[0] - 1)
            assert c.minor / 0.25 == pytest.approx(k_true, rel=0.04)


def test_ground_truth_masks_recover_known_psd(piles):
    """Measurement + sampling + PSD chain, isolated from segmentation errors."""
    st = Settings()
    psds, truths = [], []
    for pile in piles:
        m, roi, k = _gt_measure(pile, st)
        r = compute_results([m.psd], st, with_band=False)
        assert r.sizes["P50"].source == "measured"
        assert r.sizes["P50"].value == pytest.approx(pile.truth_at(0.5), rel=0.06)
        assert r.sizes["P80"].value == pytest.approx(pile.truth_at(0.8), rel=0.10)
        psds.append(m.psd)
        truths.append((pile, _solid_m2(pile, roi, k)))
    # pooled over photos the single-photo boulder noise averages out
    pooled = compute_results(psds, st, with_band=False)
    grid = np.geomspace(0.01, 3.0, 600)
    num = sum(s * np.interp(np.log(grid), np.log(p.truth_sizes), p.truth_passing) for p, s in truths)
    true_curve = num / sum(s for _, s in truths)
    for q in (0.5, 0.8):
        t = float(np.exp(np.interp(q, true_curve, np.log(grid))))
        assert pooled.sizes[f"P{int(q * 100)}"].value == pytest.approx(t, rel=0.05)


def test_classical_pipeline_end_to_end(piles):
    """Balls auto-detected -> scale field -> classical segmentation -> PSD (fast engine)."""
    pile = piles[0]
    cands = detect_spheres(pile.rgb, "magenta", max_count=2)
    refs = [sphere_ref(c.cx, c.cy, c.minor, 0.25, major_px=c.major, angle=c.angle) for c in cands]
    st = Settings.model_validate({"segmentation": {"engine": "classical"}})
    prep = prepare(pile.rgb, refs, None, st)
    seg = segment(prep, st)
    m = measure(seg.labels, prep.roi, prep.k_map, st)
    r = compute_results([m.psd], st, with_band=False)
    assert seg.n_fragments > 150
    for q, tol in ((0.5, 0.60), (0.8, 0.40)):
        v = r.sizes[f"P{int(q * 100)}"].value
        assert v is not None
        assert abs(v / pile.truth_at(q) - 1) < tol  # see docs/methods.md: classical over-merges fines beds


def test_close_up_and_wide_shot_pool_to_the_known_psd():
    # a close-up resolves the fines and a wide shot holds the boulders: pooled, the curve should have both ends
    st = Settings()
    shots = [
        make_pile(1200, 900, k_top=450, k_bottom=900, seed=11),  # about 2 m^2 of pile, fines resolved
        make_pile(1600, 1200, k_top=60, k_bottom=200, seed=12),  # about 140 m^2, fines too small to see
    ]
    psds, truths = [], []
    for pile in shots:
        m, roi, k = _gt_measure(pile, st)
        psds.append(m.psd)
        truths.append((pile, _solid_m2(pile, roi, k)))
    pooled = compute_results(psds, st, with_band=False)
    wide = compute_results(psds[1:], st, with_band=False)
    grid = np.geomspace(0.005, 3.0, 800)
    num = sum(s * np.interp(np.log(grid), np.log(p.truth_sizes), p.truth_passing) for p, s in truths)
    true_curve = num / sum(s for _, s in truths)

    assert pooled.curve.x_min < 0.5 * wide.curve.x_min
    assert pooled.curve.x_max == pytest.approx(wide.curve.x_max)
    for x in (0.02, 0.03, 0.045):  # measured only thanks to the close-up
        assert passing_at(wide.curve, x) is None
        t = float(np.interp(np.log(x), np.log(grid), true_curve))
        assert passing_at(pooled.curve, x) == pytest.approx(t, abs=0.02)
    for q in (0.5, 0.8):
        t = float(np.exp(np.interp(q, true_curve, np.log(grid))))
        assert pooled.sizes[f"P{int(q * 100)}"].value == pytest.approx(t, rel=0.05)
