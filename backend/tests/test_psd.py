from __future__ import annotations

import math

import numpy as np
import pytest

from granulo.distributions import MODELS, fit_curve, fit_fragments_mle, get_model
from granulo.measure import admissible_grid, area_summary, ht_weights, measure_fragments
from granulo.psd import (
    SIEVES,
    Curve,
    bootstrap_band,
    curve_from,
    fit_models,
    isotonic,
    judge_fits,
    mean_size,
    merge_curves,
    outlier_photos,
    passing_at,
    photo_psd,
    pool_psds,
    size_at,
)
from granulo.segment import VOID


def disc(shape, cx, cy, r):
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r


# ---------------------------------------------------------------- measurement


def test_disc_and_rectangle_metrics_constant_scale():
    k = 100.0
    lab = np.zeros((300, 400), np.uint32)
    lab[disc(lab.shape, 120, 150, 40)] = 1
    lab[100:140, 250:350] = 2  # 40 x 100 px rectangle
    roi = np.ones_like(lab, bool)
    f = measure_fragments(lab, roi, np.full(lab.shape, k))
    assert list(f.ids) == [1, 2]
    d = 80 / k
    assert f.ecd_m[0] == pytest.approx(d, rel=0.01)
    assert f.minor_m[0] == pytest.approx(d, rel=0.02)
    assert f.major_m[0] == pytest.approx(d, rel=0.02)
    assert f.feret_min_m[0] == pytest.approx(d, rel=0.03)
    assert f.feret_max_m[0] == pytest.approx(d, rel=0.03)
    assert f.radius_m[0] == pytest.approx(d / 2, rel=0.03)
    assert f.solidity[0] > 0.95
    # rectangle: moment-ellipse minor axis = 4*sigma = 4*40/sqrt(12); Feret width 40 px; Feret max = diagonal
    assert f.minor_m[1] == pytest.approx(4 * 40 / np.sqrt(12) / k, rel=0.01)
    assert f.feret_min_m[1] == pytest.approx(0.40, rel=0.01)
    assert f.feret_max_m[1] == pytest.approx(np.hypot(40, 100) / k, rel=0.02)
    assert abs(abs(f.orientation_deg[1]) - 0) < 1 or abs(abs(f.orientation_deg[1]) - 180) < 1
    assert not f.touches_edge.any()


def test_real_area_under_perspective_and_edge_flags():
    h, w = 200, 300
    yy = np.arange(h, dtype=float)[:, None]
    k = np.broadcast_to(100.0 + 2.0 * yy, (h, w))
    lab = np.zeros((h, w), np.uint32)
    lab[20:60, 30:90] = 1
    lab[150:200, 200:260] = 2  # touches the image border
    lab[100:120, 0:40] = VOID
    roi = np.ones((h, w), bool)
    f = measure_fragments(lab, roi, k)
    expect = 60 * float(np.sum(1.0 / (100.0 + 2.0 * np.arange(20, 60)) ** 2))
    assert f.area_m2[0] == pytest.approx(expect, rel=1e-9)
    assert f.touches_edge.tolist() == [False, True]
    s = area_summary(lab, roi, k)
    assert s.roi_m2 == pytest.approx(float(np.sum(1.0 / k**2)))
    assert s.void_m2 == pytest.approx(40 * float(np.sum(1.0 / (100.0 + 2.0 * np.arange(100, 120)) ** 2)))
    assert s.solid_m2 == pytest.approx(s.roi_m2 - s.void_m2)


def test_roi_boundary_counts_as_edge():
    lab = np.zeros((100, 100), np.uint32)
    lab[40:60, 40:60] = 1
    roi = np.ones_like(lab, bool)
    roi[:, 60:] = False  # fragment's right side meets the exclusion
    f = measure_fragments(lab, roi, np.full(lab.shape, 50.0))
    assert f.touches_edge.tolist() == [True]


# ---------------------------------------------------------------- sampling


def test_admissible_area_matches_miles_lantuejoul_window():
    k = 100.0
    roi = np.ones((300, 400), bool)  # 3 m x 4 m
    g = admissible_grid(roi, np.full(roi.shape, k))
    assert g.roi_m2 == pytest.approx(12.0)
    assert g.area(0.0, 50.0) == pytest.approx(12.0, rel=1e-6)
    # centroid must be >= R from every side: (4 - 2R)(3 - 2R)
    for r in (0.25, 0.5, 1.0):
        assert g.area(r, 50.0) == pytest.approx((4 - 2 * r) * (3 - 2 * r), rel=0.03)
    assert g.area(0.1, 150.0) == 0.0  # not resolvable anywhere


def test_region_area_under_perspective():
    h, w = 300, 400
    k = np.broadcast_to(100.0 + np.arange(h, dtype=float)[:, None], (h, w))
    g = admissible_grid(np.ones((h, w), bool), k)
    # rows with k >= 250 -> y >= 150:  w * sum of 1/k^2 ~ 400 * (1/250 - 1/400)
    assert float(g.region_area(250.0)) == pytest.approx(400 * (1 / 249.5 - 1 / 399.5), rel=0.02)


def test_ht_weights():
    k = 100.0
    lab = np.zeros((300, 400), np.uint32)
    lab[disc(lab.shape, 200, 150, 20)] = 1
    lab[disc(lab.shape, 395, 150, 20)] = 2  # cut by the border
    roi = np.ones_like(lab, bool)
    kk = np.full(lab.shape, k)
    f = measure_fragments(lab, roi, kk)
    g = admissible_grid(roi, kk)
    w = ht_weights(f, g, n_min_px=12)
    expect = 12.0 / ((4 - 2 * f.radius_m[0]) * (3 - 2 * f.radius_m[0]))
    assert w[0] == pytest.approx(expect, rel=0.03)
    assert w[1] == 0.0


# ---------------------------------------------------------------- PSD


def random_disc_field(seed=3, shape=(1400, 1700), r_big=25, r_med=10, n_big=258, n_med=930):
    """Stationary random field of non-overlapping discs (centres also beyond the canvas edges)."""
    rng = np.random.default_rng(seed)
    lab = np.zeros(shape, np.uint32)
    nxt = 1
    n_big_placed = 0
    for r, n in ((r_big, n_big), (r_med, n_med)):
        placed, tries = 0, 0
        while placed < n and tries < 60000:
            tries += 1
            cx, cy = rng.uniform(-r, shape[1] + r), rng.uniform(-r, shape[0] + r)
            x0, x1 = int(max(0, cx - r - 2)), int(min(shape[1], cx + r + 3))
            y0, y1 = int(max(0, cy - r - 2)), int(min(shape[0], cy + r + 3))
            if x1 <= x0 or y1 <= y0:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1]
            d2 = (xx - cx) ** 2 + (yy - cy) ** 2
            if np.any(lab[y0:y1, x0:x1][d2 <= (r + 2) ** 2] != 0):
                continue
            lab[y0:y1, x0:x1][d2 <= r * r] = nxt
            nxt += 1
            placed += 1
        if r == r_big:
            n_big_placed = placed
    return lab, n_big_placed


K = 400.0  # px/m: big discs 0.125 m, medium 0.05 m, N_min = 12 px resolves 0.03 m
WINDOWS = [(0, 700, 0, 850), (0, 700, 850, 1700), (700, 1400, 0, 850), (700, 1400, 850, 1700)]


def window_psd(lab_full, y0, y1, x0, x1, k=K):
    lab = lab_full[y0:y1, x0:x1].copy()
    roi = np.ones(lab.shape, bool)
    kk = np.full(lab.shape, k)
    f = measure_fragments(lab, roi, kk)
    g = admissible_grid(roi, kk)
    return photo_psd(f, g, lab, roi, kk, n_min_px=12, areas=area_summary(lab, roi, kk)), lab


def truth(labs, n_big):
    px = sum(lab.size for lab in labs)
    big = sum(int(((lab > 0) & (lab <= n_big)).sum()) for lab in labs)
    med = sum(int((lab > n_big).sum()) for lab in labs)
    return big / px, med / px


@pytest.fixture(scope="module")
def field():
    lab, n_big = random_disc_field()
    psds, labs = zip(*(window_psd(lab, *w) for w in WINDOWS), strict=True)
    return list(psds), list(labs), n_big


def test_local_delesse_recovers_composition(field):
    psds, labs, n_big = field
    a_big, a_med = truth(labs, n_big)
    c = curve_from(pool_psds(psds))
    assert c.x_min == pytest.approx(SIEVES[SIEVES >= 12 / K][0])
    # between the disc sizes (0.05 m, 0.125 m): everything but the big discs passes
    assert passing_at(c, 0.0905) == pytest.approx(1 - a_big, abs=0.04)
    # below both sizes only the unsegmented solid ("fines") passes
    assert passing_at(c, 0.0453) == pytest.approx(1 - a_big - a_med, abs=0.04)
    assert np.all(np.diff(c.points()[1]) >= -1e-12)
    assert c.points()[1][-1] == pytest.approx(1.0)
    one = curve_from(psds[0])  # a single window is noisier but in the same place
    assert passing_at(one, 0.0905) == pytest.approx(1 - a_big, abs=0.08)


def test_resolved_and_manual_fines(field):
    psds, labs, n_big = field
    a_big, a_med = truth(labs, n_big)
    c = curve_from(pool_psds(psds), fines="resolved")
    # resolved-only curve: share of medium discs among resolved fragments
    assert passing_at(c, 0.0905) == pytest.approx(a_med / (a_med + a_big), abs=0.05)
    assert c.points()[1][0] == 0.0
    m = curve_from(psds[0], fines="manual", manual_fines=0.3)
    assert m.points()[1][0] == pytest.approx(0.3)
    v = curve_from(psds[0], weighting="volume")
    assert v.method == "resolved" and v.warnings


def test_pooling_and_bootstrap(field):
    psds, _, _ = field
    a, b = psds[0], psds[3]
    pooled = curve_from(pool_psds([a, b]))
    ca, cb = curve_from(a), curve_from(b)
    for x in (0.0453, 0.0905):
        lo, hi = sorted([passing_at(ca, x), passing_at(cb, x)])
        assert lo - 1e-9 <= passing_at(pooled, x) <= hi + 1e-9
    same = merge_curves([a, a], mode="equal")
    assert np.allclose(same.points()[1], ca.points()[1])
    band = bootstrap_band(psds, n_boot=60)
    ok = np.isfinite(band.lower) & np.isfinite(band.upper)
    assert ok.any() and np.all(band.lower[ok] <= band.upper[ok] + 1e-12)
    # 68 % of this field is unresolved fines, so P50 may sit below X_min (no measured value)
    assert set(band.size_ci) == {"P50", "P80"}
    for lo, hi in band.size_ci.values():
        assert (lo is None and hi is None) or lo <= hi
    assert outlier_photos(psds) == []


def test_isotonic_and_size_at():
    y = np.array([0.1, 0.3, 0.2, 0.5, 0.4, 0.9])
    iso = isotonic(y)
    assert np.all(np.diff(iso) >= 0) and iso.sum() == pytest.approx(y.sum())
    from granulo.psd import Curve

    x = np.array([0.1, 0.2, 0.4, 0.8])
    c = Curve(x, np.array([0.1, 0.4, 0.8, 1.0]), np.ones(4, bool), 0.1, 0.8, "t", "area")
    assert size_at(c, 0.4) == pytest.approx(0.2)
    assert size_at(c, 0.6) == pytest.approx(np.sqrt(0.2 * 0.4))
    assert size_at(c, 0.05) is None


FIT_SIEVES = np.geomspace(0.01, 3.0, 40)

TRUE = {
    "rosin_rammler": {"xc": 0.35, "n": 1.2},
    "kuz_ram": {"x50": 0.3, "n": 1.2},
    "swebrec": {"x50": 0.25, "xmax": 1.8, "b": 2.4},
    "ggs": {"k": 1.2, "m": 0.7},
    "tcm": {"a": 0.4, "b": 1.4, "Fc": 0.15, "c": 0.002, "d": 0.8},
}


@pytest.mark.parametrize("key", list(MODELS))
def test_cdf_is_monotone_and_bounded(key):
    model = get_model(key)
    p = model.cdf(FIT_SIEVES, TRUE[key])
    assert np.all(np.diff(p) >= -1e-12)
    assert np.all((p >= 0) & (p <= 1))
    assert p[0] < 0.3 and p[-1] > 0.9


@pytest.mark.parametrize("key", list(MODELS))
def test_ppf_inverts_cdf(key):
    model = get_model(key)
    q = np.array([0.1, 0.2, 0.5, 0.8, 0.9])
    x = model.ppf(q, TRUE[key])
    assert np.allclose(model.cdf(x, TRUE[key]), q, atol=1e-6)


@pytest.mark.parametrize("key", list(MODELS))
def test_pdf_matches_derivative(key):
    model = get_model(key)
    x = np.geomspace(0.02, 1.0, 15)
    h = 1e-5
    numeric = (model.cdf(x * (1 + h), TRUE[key]) - model.cdf(x * (1 - h), TRUE[key])) / (2 * h * x)
    assert np.allclose(model.pdf(x, TRUE[key]), numeric, rtol=1e-3, atol=1e-6)


@pytest.mark.parametrize("key", ["rosin_rammler", "kuz_ram", "swebrec", "ggs", "tcm"])
def test_lsq_recovers_parameters_from_noisy_curve(key):
    model = get_model(key)
    rng = np.random.default_rng(1)
    truth = TRUE[key]
    p = np.clip(model.cdf(FIT_SIEVES, truth) + rng.normal(0, 0.003, FIT_SIEVES.size), 0, 1)
    p = np.maximum.accumulate(p)
    res = fit_curve(model, FIT_SIEVES, p)
    assert res.success, res.message
    assert res.rmse < 0.01
    assert res.r2 > 0.995
    for name, value in res.params.items():
        tol = 0.25 if (key == "swebrec" and name == "xmax") else 0.12
        assert value == pytest.approx(truth[name], rel=tol), f"{key}.{name}"


def test_tcm_reduces_to_rosin_rammler_when_fc_is_zero():
    rr, tcm = get_model("rosin_rammler"), get_model("tcm")
    p_rr = rr.cdf(FIT_SIEVES, {"xc": 0.4, "n": 1.4})
    p_tcm = tcm.cdf(FIT_SIEVES, {"a": 0.4, "b": 1.4, "Fc": 0.0, "c": 0.002, "d": 0.8})
    assert np.allclose(p_rr, p_tcm)


def test_fitted_kuz_ram_is_rosin_rammler_with_the_median():
    """Kuz-Ram's curve, 1 - exp[-ln2*(x/x50)^n], is Rosin-Rammler with xc = x50 / ln2^(1/n)."""
    kr, rr = get_model("kuz_ram"), get_model("rosin_rammler")
    x50, n = 0.3, 1.2
    xc = x50 / math.log(2) ** (1 / n)
    assert np.allclose(kr.cdf(FIT_SIEVES, {"x50": x50, "n": n}), rr.cdf(FIT_SIEVES, {"xc": xc, "n": n}))
    assert kr.cdf(np.array([x50]), {"x50": x50, "n": n})[0] == pytest.approx(0.5)
    assert kr.derived({"x50": x50, "n": n})["xc"] == pytest.approx(xc)
    p = rr.cdf(FIT_SIEVES, {"xc": xc, "n": n})
    a, b = fit_curve(kr, FIT_SIEVES, p), fit_curve(rr, FIT_SIEVES, p)
    assert a.params["x50"] == pytest.approx(x50, rel=1e-3) and a.params["n"] == pytest.approx(n, rel=1e-3)
    assert a.rmse == pytest.approx(b.rmse, abs=1e-6)


def test_tcm_fines_parameters_fixed_by_default():
    tcm = get_model("tcm")
    p = tcm.cdf(FIT_SIEVES, TRUE["tcm"])
    res = fit_curve(tcm, FIT_SIEVES, p, x_min=0.03)
    assert set(res.params) == {"a", "b", "Fc"}
    assert res.fixed == {"c": 0.002, "d": 0.8}
    assert res.params["Fc"] == pytest.approx(0.15, abs=0.02)


def test_swebrec_xmax_stays_above_largest_measured_size():
    model = get_model("swebrec")
    p = model.cdf(FIT_SIEVES, TRUE["swebrec"])
    res = fit_curve(model, FIT_SIEVES, p)
    largest = FIT_SIEVES[p < 0.999].max()
    assert res.params["xmax"] > largest


def test_ggs_fit_uses_only_the_lower_part_of_the_curve():
    model = get_model("ggs")
    rr = get_model("rosin_rammler")
    p = rr.cdf(FIT_SIEVES, {"xc": 0.35, "n": 1.0})
    res = fit_curve(model, FIT_SIEVES, p)
    assert res.success
    used_max = res.x_range[1]
    assert rr.cdf(np.array([used_max]), {"xc": 0.35, "n": 1.0})[0] <= 0.83


def test_mle_recovers_rr_from_left_truncated_samples():
    rr = get_model("rosin_rammler")
    rng = np.random.default_rng(7)
    xs = rr.ppf(rng.uniform(0, 1, 4000), {"xc": 0.3, "n": 1.5})
    x_min = 0.08
    xs = xs[xs >= x_min]
    res = fit_fragments_mle(rr, xs, np.ones_like(xs), x_min=x_min)
    assert res.success
    assert res.params["n"] == pytest.approx(1.5, rel=0.08)
    assert res.params["xc"] == pytest.approx(0.3, rel=0.06)


SIZES = np.geomspace(0.001, 4.0, 120)


def _curve(passing, x_min=None, x_max=None) -> Curve:
    p = np.where(SIZES >= (x_min or 0), passing, np.nan)
    ok = np.isfinite(p)
    return Curve(
        SIZES, p, ok, x_min or float(SIZES[0]), x_max or float(SIZES[-1]), "local_delesse", "area", []
    )


def test_mean_size_of_a_fully_measured_curve():
    # passing rises evenly from 0 at 0.1 m to 1 at 0.5 m: the mean is halfway
    m = mean_size(_curve(np.clip((SIZES - 0.1) / 0.4, 0, 1)), None)
    assert m.source == "measured" and m.value == pytest.approx(0.3, rel=0.01)


def test_mean_size_takes_the_unmeasured_part_from_the_model():
    rr = get_model("rosin_rammler")
    passing = rr.cdf(SIZES, {"xc": 0.4, "n": 1.0})  # exponential: its mean is xc
    fine_gap = _curve(passing, x_min=0.05)  # sizes under 50 mm carry about 1 % of the mean
    fit = fit_curve(rr, *fine_gap.points(), x_min=0.05)
    m = mean_size(fine_gap, fit)
    assert m.value == pytest.approx(0.4, rel=0.02) and m.source == "measured"
    big_gap = mean_size(_curve(passing, x_min=0.4), fit)  # now they carry about a quarter of it
    assert big_gap.value == pytest.approx(0.4, rel=0.02) and big_gap.source == "model"
    assert mean_size(fine_gap, None).value is None


def test_lowest_error_wins_and_only_an_exact_tie_goes_to_fewer_parameters():
    from granulo.settings import Settings

    sw = get_model("swebrec")
    sizes = FIT_SIEVES
    p = sw.cdf(sizes, {"x50": 0.25, "xmax": 1.5, "b": 2.2})
    curve = Curve(sizes, p, np.ones(sizes.size, bool), None, float(sizes[-1]), "resolved", "area")
    st = Settings()
    fits = fit_models(curve, st)
    best = judge_fits(fits, curve, list(st.fit.models))
    errors = {k: round(f.rmse, 4) for k, f in fits.items() if f.success}
    assert errors[best] == min(errors.values())
    assert fits[best].rank == 1
    # Kuz-Ram and Rosin-Rammler are the same curve: equal errors, consecutive ranks
    assert errors["kuz_ram"] == errors["rosin_rammler"]
    assert abs(fits["kuz_ram"].rank - fits["rosin_rammler"].rank) == 1
