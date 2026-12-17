from __future__ import annotations

import io

import cv2
import numpy as np
import pytest
from PIL import Image

from granulo.imaging import UnsupportedImage, load_image, open_ground, sniff_mime, working_copy
from granulo.scale import (
    ScaleRef,
    aruco_ref_from_corners,
    detect_aruco,
    detect_spheres,
    fit_scale_field,
    line_ref,
    sphere_at,
    sphere_ref,
)


def plane_k(x, y, f=1000.0, cx=600.0, cy=450.0, normal=(0.0, 0.7, 0.714), h=8.0):
    """True f/Z for a pinhole camera looking at the plane n*X = h."""
    xp, yp = (np.asarray(x) - cx) / f, (np.asarray(y) - cy) / f
    n1, n2, n3 = normal
    return f * (n1 * xp + n2 * yp + n3) / h


def test_rows_model_is_exact_for_a_level_camera():
    refs = [ScaleRef("sphere", 300, 200, plane_k(300, 200)), ScaleRef("sphere", 900, 800, plane_k(900, 800))]
    fld = fit_scale_field(refs, image_shape=(900, 1200))
    assert fld.model == "rows"
    xs, ys = np.array([50, 600, 1150, 100]), np.array([100, 450, 880, 700])
    assert np.allclose(fld.k(xs, ys), plane_k(xs, ys), rtol=1e-9)


def test_affine_model_handles_camera_roll():
    normal = (0.25, 0.65, 0.717)
    pts = [(200, 150), (1000, 300), (600, 850), (150, 700)]
    refs = [ScaleRef("sphere", x, y, plane_k(x, y, normal=normal)) for x, y in pts]
    fld = fit_scale_field(refs, image_shape=(900, 1200))
    assert fld.model == "affine"
    xs, ys = np.array([10, 1190, 600]), np.array([20, 890, 400])
    assert np.allclose(fld.k(xs, ys), plane_k(xs, ys, normal=normal), rtol=1e-9)
    assert fld.loo_rel is not None and fld.loo_rel < 1e-9


def test_two_refs_at_same_height_fall_back_to_constant():
    refs = [ScaleRef("sphere", 100, 500, 100.0), ScaleRef("sphere", 1000, 520, 110.0)]
    fld = fit_scale_field(refs, image_shape=(900, 1200))
    assert fld.model == "constant"
    assert fld.k(0, 0) == pytest.approx(105.0)
    assert any("same height" in w for w in fld.warnings)


def test_vanishing_line_inside_photo_is_flagged():
    refs = [ScaleRef("sphere", 600, 800, 100.0), ScaleRef("sphere", 600, 500, 40.0)]
    fld = fit_scale_field(refs, image_shape=(900, 1200))
    assert any("reaches zero" in w for w in fld.warnings)


def test_scaled_field_matches_resampled_coordinates():
    refs = [ScaleRef("sphere", 300, 200, plane_k(300, 200)), ScaleRef("sphere", 900, 800, plane_k(900, 800))]
    fld = fit_scale_field(refs)
    s = 0.37
    work = fld.scaled(s)
    for x, y in [(100, 100), (700, 650)]:
        assert work.k(x * s, y * s) == pytest.approx(s * fld.k(x, y))


def test_field_roundtrip_dict():
    refs = [ScaleRef("line", 1, 2, 3.0, meta={"a": 1})]
    fld = fit_scale_field(refs)
    again = type(fld).from_dict(fld.to_dict())
    assert again.k(5, 5) == pytest.approx(fld.k(5, 5)) and again.refs[0].meta == {"a": 1}


def test_line_reference():
    r = line_ref(0, 0, 300, 400, 2.5)
    assert r.k == pytest.approx(200.0) and (r.x, r.y) == (150, 200)


def _ellipse_coverage(shape, cx, cy, major, minor, ang_deg, ss=8):
    """Exact-ish pixel coverage of an ellipse by supersampling (pixel centres at integers)."""
    h, w = shape
    off = (np.arange(ss) + 0.5) / ss - 0.5
    ys = np.arange(h)[:, None, None, None] + off[None, None, :, None]
    xs = np.arange(w)[None, :, None, None] + off[None, None, None, :]
    t = np.deg2rad(ang_deg)
    dx, dy = xs - cx, ys - cy
    u = dx * np.cos(t) + dy * np.sin(t)
    v = -dx * np.sin(t) + dy * np.cos(t)
    inside = (u / (major / 2)) ** 2 + (v / (minor / 2)) ** 2 <= 1.0
    return inside.mean(axis=(2, 3))


def _ball_image(balls, shape=(700, 900)):
    rng = np.random.default_rng(0)
    img = rng.integers(90, 170, size=(*shape, 3)).astype(np.float32)  # grey rock-like noise
    magenta = np.array([230, 30, 200], np.float32)
    for cx, cy, major, minor, ang in balls:
        y0, y1 = int(cy - major), int(cy + major) + 2
        x0, x1 = int(cx - major), int(cx + major) + 2
        cov = _ellipse_coverage((y1 - y0, x1 - x0), cx - x0, cy - y0, major, minor, ang)[..., None]
        img[y0:y1, x0:x1] = cov * magenta + (1 - cov) * img[y0:y1, x0:x1]
    return np.clip(img, 0, 255).astype(np.uint8)


def test_detects_magenta_balls_and_uses_minor_axis():
    balls = [(200.0, 150.0, 66.0, 60.0, 30.0), (650.0, 520.0, 130.0, 120.0, 80.0)]
    img = _ball_image(balls)
    found = detect_spheres(img, "magenta")
    assert len(found) == 2
    found.sort(key=lambda e: e.cy)
    for e, (cx, cy, major, minor, _) in zip(found, balls, strict=True):
        assert e.cx == pytest.approx(cx, abs=0.8) and e.cy == pytest.approx(cy, abs=0.8)
        assert e.minor == pytest.approx(minor, rel=0.02)
        assert e.major == pytest.approx(major, rel=0.02)
    ref = sphere_ref(found[1].cx, found[1].cy, found[1].minor, 0.25, major_px=found[1].major)
    assert ref.k == pytest.approx(120.0 / 0.25, rel=0.02)


def test_a_click_finds_the_ball_under_it():
    img = _ball_image([(200.0, 150.0, 66.0, 60.0, 30.0), (650.0, 520.0, 130.0, 120.0, 80.0)])
    near = sphere_at(img, 690, 500, "magenta")  # off-centre, inside the ball
    assert near.refined and (near.cx, near.cy) == (pytest.approx(650, abs=0.8), pytest.approx(520, abs=0.8))
    assert near.minor == pytest.approx(120.0, rel=0.02)
    assert sphere_at(img, 200, 195, "magenta") is None  # just outside the ball
    assert sphere_at(img, 200, 195, "magenta", reach_px=20).minor == pytest.approx(60.0, rel=0.02)
    assert sphere_at(img, 420, 330, "magenta", reach_px=20) is None  # rock
    assert sphere_at(img, 650, 520, "blue") is None  # another ball colour


def test_no_balls_found_in_plain_rock_texture():
    rng = np.random.default_rng(3)
    img = rng.integers(60, 200, size=(400, 500, 3), dtype=np.uint8)
    assert detect_spheres(img, "magenta") == []


def test_aruco_k_uses_unforeshortened_direction():
    # 0.2 m marker at 1000 px/m, compressed to 60 % vertically (a tilted marker).
    s, k = 0.2, 1000.0
    corners = np.array(
        [[100, 100], [100 + s * k, 100], [100 + s * k, 100 + 0.6 * s * k], [100, 100 + 0.6 * s * k]]
    )
    ref = aruco_ref_from_corners(corners, s)
    assert ref.k == pytest.approx(k, rel=1e-6)
    assert ref.meta["foreshortening"] == pytest.approx(0.6, rel=1e-6)


def test_aruco_detection_on_rendered_marker():
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    marker = cv2.aruco.generateImageMarker(dic, 7, 200)
    canvas = np.full((500, 500), 255, np.uint8)
    canvas[150:350, 150:350] = marker
    rgb = cv2.cvtColor(canvas, cv2.COLOR_GRAY2RGB)
    refs = detect_aruco(rgb, marker_size_m=0.2)
    assert len(refs) == 1 and refs[0].meta["id"] == 7
    assert refs[0].k == pytest.approx(1000.0, rel=0.02)


def test_small_ball_is_flagged():
    # the far ball is 30 px across: its outline is found to about a pixel, so the scale is rough
    near = sphere_ref(600, 800, 120.0, 0.25)
    far = sphere_ref(600, 200, 30.0, 0.25)
    fld = fit_scale_field([near, far], image_shape=(900, 1200))
    assert any("only 30 px across" in w for w in fld.warnings)
    big = fit_scale_field([near, sphere_ref(600, 200, 60.0, 0.25)], image_shape=(900, 1200))
    assert not any("px across" in w for w in big.warnings)


def _encode(im: Image.Image, fmt: str, **kw) -> bytes:
    buf = io.BytesIO()
    im.save(buf, fmt, **kw)
    return buf.getvalue()


def _test_image(w: int = 64, h: int = 40) -> Image.Image:
    a = np.zeros((h, w, 3), np.uint8)
    a[: h // 2, : w // 2] = (255, 0, 0)  # red top-left quadrant marks the orientation
    return Image.fromarray(a)


@pytest.mark.parametrize(
    "fmt,mime",
    [
        ("JPEG", "image/jpeg"),
        ("PNG", "image/png"),
        ("WEBP", "image/webp"),
        ("TIFF", "image/tiff"),
        ("BMP", "image/bmp"),
    ],
)
def test_format_is_sniffed_from_content(fmt, mime):
    data = _encode(_test_image(), fmt)
    assert sniff_mime(data[:32]) == mime
    img = load_image(data)
    assert img.mime == mime and img.rgb.shape == (40, 64, 3) and img.rgb.dtype == np.uint8


def test_exif_orientation_is_applied():
    im = _test_image()
    exif = Image.Exif()
    exif[0x0112] = 6  # stored sideways: display rotated 90 degrees clockwise
    exif[0x0132] = "2026:11:30 14:05:09"
    img = load_image(_encode(im, "JPEG", exif=exif, quality=95))
    assert img.orientation == 6 and img.rgb.shape == (64, 40, 3)
    # after a 90 degrees clockwise turn the red quadrant is at the top-right
    assert img.rgb[5, -5, 0] > 200 and img.rgb[5, 5, 0] < 60
    assert img.exif["taken_at"] == "2026-11-30T14:05:09"


def test_alpha_is_dropped_and_grey_expanded():
    rgba = Image.fromarray(np.full((10, 12, 4), 200, np.uint8), "RGBA")
    assert load_image(_encode(rgba, "PNG")).rgb.shape == (10, 12, 3)
    grey = Image.fromarray(np.full((10, 12), 90, np.uint8), "L")
    assert load_image(_encode(grey, "PNG")).rgb.shape == (10, 12, 3)


def test_heic():
    pillow_heif = pytest.importorskip("pillow_heif")
    pillow_heif.register_heif_opener()
    try:
        data = _encode(_test_image(128, 96), "HEIF", quality=90)
    except (KeyError, OSError, ValueError) as exc:  # wheel built without an encoder
        pytest.skip(f"no HEIF encoder: {exc}")
    img = load_image(data)
    assert img.mime == "image/heic" and img.rgb.shape == (96, 128, 3)
    assert img.rgb[10, 10, 0] > 180


def test_unsupported_and_corrupt():
    with pytest.raises(UnsupportedImage):
        load_image(b"%PDF-1.7 not a photo")
    with pytest.raises(UnsupportedImage):
        load_image(_encode(_test_image(), "PNG")[:60])


def test_working_copy_scale():
    rgb = np.zeros((3000, 4000, 3), np.uint8)
    work, s = working_copy(rgb, 2048)
    assert work.shape == (1536, 2048, 3) and s == pytest.approx(0.512)
    small, s1 = working_copy(rgb[:100, :100], 2048)
    assert small.shape == (100, 100, 3) and s1 == 1.0


def test_open_ground_finds_a_road_and_what_lies_beyond_it():
    rng = np.random.default_rng(0)
    h, w = 300, 400
    img = np.full((h, w, 3), 170, np.uint8)
    # a pile below row 150: blocks 30 px across with dark gaps between them
    for y in range(150, h, 30):
        for x in range(0, w, 30):
            img[y : y + 27, x : x + 27] = rng.integers(140, 200)
            img[y + 27 : y + 30, x : x + 30] = 30
            img[y : y + 30, x + 27 : x + 30] = 30
    img[60:150] = 185  # a road, no gaps
    img[:60] = rng.integers(120, 140, (60, w, 1)).astype(np.uint8)  # the far side
    k_rows = np.full(h, 100.0)  # 100 px/m: a 0.3 m block is 30 px
    mask = open_ground(img, k_rows)
    assert mask[100].all() and mask[20].all()  # the road and what lies beyond it
    assert not mask[200:].any()  # the pile stays
