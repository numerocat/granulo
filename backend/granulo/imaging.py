"""Loading photos, quality checks, outline overlays and the analysis area."""

from __future__ import annotations

import hashlib
import io
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from skimage.segmentation import find_boundaries

from .scale import ScaleField
from .segment import VOID

SUPPORTED = ("image/jpeg", "image/png", "image/webp", "image/heic", "image/avif", "image/tiff", "image/bmp")

_HEIF_REGISTERED = False


def _register_heif() -> None:
    global _HEIF_REGISTERED
    if not _HEIF_REGISTERED:
        try:
            import pillow_heif

            pillow_heif.register_heif_opener()
        except ImportError:  # pragma: no cover
            pass
        _HEIF_REGISTERED = True


class UnsupportedImage(ValueError):
    pass


def sniff_mime(head: bytes) -> str | None:
    if head[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    if head[4:8] == b"ftyp":
        brand = head[8:12]
        if brand in (b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"mif1", b"msf1"):
            return "image/heic"
        if brand in (b"avif", b"avis"):
            return "image/avif"
    if head[:4] in (b"II*\x00", b"MM\x00*"):
        return "image/tiff"
    if head[:2] == b"BM":
        return "image/bmp"
    return None


@dataclass
class LoadedImage:
    rgb: np.ndarray  # HxWx3 uint8, EXIF orientation applied
    mime: str
    sha256: str
    exif: dict = field(default_factory=dict)
    orientation: int = 1

    @property
    def height(self) -> int:
        return int(self.rgb.shape[0])

    @property
    def width(self) -> int:
        return int(self.rgb.shape[1])


def _ratio(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _dms(values, ref) -> float | None:
    try:
        d, m, s = (float(x) for x in values)
    except (TypeError, ValueError):
        return None
    deg = d + m / 60 + s / 3600
    return -deg if ref in ("S", "W") else deg


def parse_exif(im: Image.Image) -> dict:
    out: dict = {}
    try:
        ex = im.getexif()
    except Exception:  # noqa: BLE001  (corrupt EXIF must not block loading)
        return out
    if not ex:
        return out
    base = {0x010F: "make", 0x0110: "model", 0x0112: "orientation", 0x0132: "datetime"}
    for tag, key in base.items():
        if tag in ex:
            out[key] = ex[tag]
    try:
        sub = ex.get_ifd(0x8769)
    except Exception:  # noqa: BLE001
        sub = {}
    for tag, key in {
        0x9003: "datetime_original",
        0x920A: "focal_length_mm",
        0xA405: "focal_length_35mm",
    }.items():
        if tag in sub:
            out[key] = sub[tag]
    try:
        gps = ex.get_ifd(0x8825)
    except Exception:  # noqa: BLE001
        gps = {}
    if gps:
        lat = _dms(gps.get(2), gps.get(1))
        lon = _dms(gps.get(4), gps.get(3))
        if lat is not None and lon is not None:
            out["gps_lat"], out["gps_lon"] = lat, lon
        alt = _ratio(gps.get(6))
        if alt is not None:
            out["gps_alt"] = -alt if gps.get(5) == 1 else alt
    for k in ("focal_length_mm", "focal_length_35mm"):
        if k in out:
            out[k] = _ratio(out[k])
    for k in ("make", "model"):
        if k in out:
            out[k] = str(out[k]).strip("\x00 ").strip()
    dt = out.get("datetime_original") or out.get("datetime")
    if dt:
        try:
            out["taken_at"] = datetime.strptime(str(dt), "%Y:%m:%d %H:%M:%S").isoformat()
        except ValueError:
            pass
    return out


def load_image(src: str | Path | bytes) -> LoadedImage:
    data = Path(src).read_bytes() if isinstance(src, (str, Path)) else bytes(src)
    mime = sniff_mime(data[:32])
    if mime is None:
        raise UnsupportedImage(
            "Unsupported or unrecognised image format (use JPEG, PNG, WebP, HEIC or TIFF)."
        )
    if mime in ("image/heic", "image/avif"):
        _register_heif()
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except Exception as exc:  # noqa: BLE001
        raise UnsupportedImage(f"The image could not be decoded ({exc}).") from exc
    exif = parse_exif(im)
    orientation = int(exif.get("orientation", 1) or 1)
    im = ImageOps.exif_transpose(im)
    rgb = np.asarray(im.convert("RGB"))
    return LoadedImage(
        rgb=np.ascontiguousarray(rgb),
        mime=mime,
        sha256=hashlib.sha256(data).hexdigest(),
        exif=exif,
        orientation=orientation,
    )


def working_copy(rgb: np.ndarray, max_side: int = 2048) -> tuple[np.ndarray, float]:
    """Downscale so the long side <= ``max_side``. Returns (image, s) with working = original * s."""
    h, w = rgb.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s >= 1.0:
        return rgb, 1.0
    out = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    # exact factor actually applied (rounding)
    return out, out.shape[1] / w


def encode_jpeg(rgb: np.ndarray, quality: int = 88) -> bytes:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:  # pragma: no cover
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def encode_png(arr: np.ndarray) -> bytes:
    img = (
        cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)
        if arr.ndim == 3 and arr.shape[2] == 4
        else (cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if arr.ndim == 3 else arr)
    )
    ok, buf = cv2.imencode(".png", img)
    if not ok:  # pragma: no cover
        raise RuntimeError("PNG encoding failed")
    return buf.tobytes()


@dataclass
class QualityReport:
    width: int
    height: int
    sharpness: float  # variance of the Laplacian at 1024 px long side
    dark_clipped: float  # fraction of pixels at <= 3
    bright_clipped: float  # fraction at >= 252
    mean_level: float
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def assess_quality(rgb: np.ndarray, roi: np.ndarray | None = None) -> QualityReport:
    h, w = rgb.shape[:2]
    f = min(1.0, 1024 / max(h, w))
    small = cv2.resize(rgb, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    sel = np.ones(gray.shape, bool)
    if roi is not None:
        sel = (
            cv2.resize(roi.astype(np.uint8), (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
            > 0
        )
        if not sel.any():
            sel = np.ones(gray.shape, bool)
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    sharp = float(lap[sel].var())
    g = gray[sel]
    dark, bright = float(np.mean(g <= 3)), float(np.mean(g >= 252))
    warnings = []
    if max(h, w) < 1200:
        warnings.append(f"Low resolution ({w}x{h}); small fragments will not be resolved.")
    if sharp < 60:
        warnings.append("The photo looks blurred or out of focus; edges between rocks may be missed.")
    if dark > 0.08:
        warnings.append(f"{dark:.0%} of the analysis area is black (under-exposed or deep shadow).")
    if bright > 0.05:
        warnings.append(f"{bright:.0%} of the analysis area is blown out (glare or over-exposure).")
    return QualityReport(w, h, sharp, dark, bright, float(g.mean()), warnings)


# Size ramp (small -> large), "semantic heat": pale yellow -> deep red, lightness monotone
# (checked with the dataviz validator's ordinal mode). Big = hot = oversize. No magenta: that
# colour is reserved for scale references. Keep in step with SIZE_RAMP in frontend/src/theme.ts.
_RAMP = np.array(
    [
        [255, 227, 140],
        [249, 187, 79],
        [240, 138, 50],
        [218, 90, 42],
        [181, 47, 38],
        [125, 28, 29],
    ],
    np.float32,
)


def ramp_color(t: np.ndarray) -> np.ndarray:
    """Map t in [0, 1] to RGB along the size ramp."""
    t = np.clip(np.asarray(t, np.float32), 0, 1) * (len(_RAMP) - 1)
    i0 = np.floor(t).astype(int)
    i1 = np.minimum(i0 + 1, len(_RAMP) - 1)
    f = (t - i0)[..., None]
    return _RAMP[i0] * (1 - f) + _RAMP[i1] * f


def _colour_lut(
    n: int, values: dict[int, float] | None, value_range: tuple[float, float] | None
) -> np.ndarray:
    """RGB colour per label (index = label id): by value along the size ramp, or a fixed random hue."""
    if values:
        vals = np.full(n, np.nan, np.float32)
        for k, v in values.items():
            if 0 < k < n:
                vals[k] = v
        lo, hi = value_range or (float(np.nanmin(vals)), float(np.nanmax(vals)))
        t = (vals - lo) / max(hi - lo, 1e-9)
        return ramp_color(np.nan_to_num(t, nan=0.0))
    rng = np.random.default_rng(12345)
    hues = rng.uniform(0, 180, n).astype(np.uint8)
    hsv = np.stack([hues, np.full(n, 170, np.uint8), np.full(n, 235, np.uint8)], -1)[None]
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0].astype(np.float32)


def render_overlay_rgba(
    labels: np.ndarray,
    *,
    roi: np.ndarray | None = None,
    values: dict[int, float] | None = None,
    value_range: tuple[float, float] | None = None,
    fill_alpha: float = 0.35,
    outline: tuple[int, int, int] = (255, 255, 255),
    show_voids: bool = True,
    outside_alpha: float = 0.65,
) -> np.ndarray:
    """Transparent overlay (HxWx4 uint8) to lay over the photo: fills, outlines, voids, dimmed outside."""
    frag = (labels > 0) & (labels != VOID)
    lab = np.where(frag, labels, 0).astype(np.int64)
    lut = _colour_lut(int(lab.max()) + 1, values, value_range)
    out = np.zeros((*labels.shape, 4), np.float32)
    out[..., :3] = lut[lab]
    out[..., 3] = np.where(frag, fill_alpha, 0.0)
    if show_voids:
        out[labels == VOID] = (20, 40, 120, 0.45)
    edges = find_boundaries(lab, mode="inner") & frag
    out[edges] = (*outline, 1.0)
    if roi is not None:
        out[~roi.astype(bool)] = (0, 0, 0, outside_alpha)
    out[..., 3] *= 255
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def composite(rgb: np.ndarray, rgba: np.ndarray) -> np.ndarray:
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    out = rgb.astype(np.float32) * (1 - a) + rgba[..., :3].astype(np.float32) * a
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def render_overlay(
    rgb: np.ndarray,
    labels: np.ndarray,
    *,
    roi: np.ndarray | None = None,
    values: dict[int, float] | None = None,
    value_range: tuple[float, float] | None = None,
    fill_alpha: float = 0.35,
    outline: tuple[int, int, int] = (255, 255, 255),
    show_voids: bool = True,
) -> np.ndarray:
    """Photo with the overlay burnt in (CLI, reports): fills by value or random hue, outlines, dim outside."""
    rgba = render_overlay_rgba(
        labels,
        roi=roi,
        values=values,
        value_range=value_range,
        fill_alpha=fill_alpha,
        outline=outline,
        show_voids=show_voids,
    )
    return composite(rgb, rgba)


def encode_labels_png(labels: np.ndarray) -> bytes:
    """Label map as a 24-bit RGB PNG (id = R + 256*G + 65536*B; voids = 0xFFFFFF) for hit-testing in the UI."""

    v = labels.astype(np.uint32)
    v = np.where(labels == VOID, np.uint32(0xFFFFFF), np.minimum(v, np.uint32(0xFFFFFE)))
    rgb = np.stack([v & 255, (v >> 8) & 255, (v >> 16) & 255], -1).astype(np.uint8)
    return encode_png(rgb)


Polygon = list[tuple[float, float]]


@dataclass
class RoiSpec:
    include: list[Polygon] = field(default_factory=list)  # empty -> whole image
    exclude: list[Polygon] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "include": [[list(p) for p in poly] for poly in self.include],
            "exclude": [[list(p) for p in poly] for poly in self.exclude],
        }

    @classmethod
    def from_dict(cls, d: dict | None) -> RoiSpec:
        if not d:
            return cls()
        conv = lambda polys: [[(float(x), float(y)) for x, y in poly] for poly in polys or []]  # noqa: E731
        return cls(include=conv(d.get("include")), exclude=conv(d.get("exclude")))


def _fill(mask: np.ndarray, poly: Polygon, s: float, value: int) -> None:
    if len(poly) < 3:
        return
    pts = np.round(np.asarray(poly, np.float64) * s * 16).astype(np.int32)  # 4 fractional bits
    cv2.fillPoly(mask, [pts], value, lineType=cv2.LINE_8, shift=4)


def rasterize(spec: RoiSpec, shape: tuple[int, int], s: float = 1.0) -> np.ndarray:
    """Boolean ROI mask at working resolution (working = original * s)."""
    h, w = shape
    if spec.include:
        m = np.zeros((h, w), np.uint8)
        for poly in spec.include:
            _fill(m, poly, s, 1)
    else:
        m = np.ones((h, w), np.uint8)
    for poly in spec.exclude:
        _fill(m, poly, s, 0)
    return m.astype(bool)


def far_field_keep(
    field: ScaleField, shape: tuple[int, int], roi: np.ndarray, max_ratio: float
) -> np.ndarray:
    """Pixels whose scale is within ``max_ratio`` of the closest part of the ROI (and positive).

    Far rows of an oblique photo resolve only boulders; the cut keeps the analysis where the scale is
    trustworthy (also guards against the vanishing line).
    """
    k = field.k_map(*shape)
    pos = k > 0
    if not np.any(roi & pos):
        return pos
    k_top = float(np.max(k[roi & pos]))
    return pos & (k >= k_top / max_ratio)


@dataclass
class Suggestion:
    kind: str
    label: str
    polygon: Polygon  # original coordinates
    area_frac: float

    def to_dict(self) -> dict:
        d = asdict(self)
        d["polygon"] = [list(p) for p in self.polygon]
        return d


_LABELS = {
    "hi_vis": "High-visibility clothing / paint",
    "skin": "Hand or skin",
    "smooth_ground": "Smooth ground (road, floor)",
    "open_ground": "Road or open ground",
    "sky": "Sky",
}


def _local_std(gray: np.ndarray, win: int) -> np.ndarray:
    g = gray.astype(np.float32)
    m = cv2.blur(g, (win, win))
    m2 = cv2.blur(g * g, (win, win))
    return np.sqrt(np.maximum(m2 - m * m, 0))


def _components(mask: np.ndarray, min_frac: float, touching_top: bool = False) -> list[np.ndarray]:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = []
    total = mask.size
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_frac * total:
            continue
        if touching_top and stats[i, cv2.CC_STAT_TOP] > 0:
            continue
        out.append(lab == i)
    return out


def _touches_border(comp: np.ndarray) -> bool:
    return bool(comp[0].any() or comp[-1].any() or comp[:, 0].any() or comp[:, -1].any())


def _to_polygons(comp: np.ndarray, s_from_work: float, margin_px: int) -> list[Polygon]:
    m = comp.astype(np.uint8)
    if margin_px > 0:
        m = cv2.dilate(
            m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin_px + 1, 2 * margin_px + 1))
        )
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in contours:
        if cv2.contourArea(c) < 50:
            continue
        eps = 0.004 * cv2.arcLength(c, True)
        a = cv2.approxPolyDP(c, eps, True).reshape(-1, 2).astype(np.float64)
        polys.append([(float(x / s_from_work), float(y / s_from_work)) for x, y in a])
    return polys


def open_ground(
    rgb: np.ndarray, k_rows: np.ndarray, *, block_m: float = 0.3, reach: float = 0.6
) -> np.ndarray:
    """Road, floor or other open ground, and what lies beyond it.

    In a pile every point is within about a block of a dark gap between rocks; on a road or a floor there
    are no gaps for metres. ``k_rows`` is the scale (px/m) of each row, so "a block" is measured in metres
    and the test works the same near the camera and far from it. Open ground found in the upper half of
    the photo also takes everything above it (a quarry wall, another pile): that is not the pile measured.
    """
    h, w = rgb.shape[:2]
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gaps = (g < 0.55 * cv2.blur(g, (31, 31))).astype(np.uint8)
    gaps = cv2.morphologyEx(gaps, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))  # specks on a road are not gaps
    dist = cv2.distanceTransform(1 - gaps, cv2.DIST_L2, 5)
    block = block_m * np.maximum(np.asarray(k_rows, np.float32), 1.0)[:, None]
    core = (dist / block > reach).astype(np.uint8)
    ksz = max(5, round(0.033 * max(h, w))) | 1
    core = cv2.morphologyEx(core, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
    found = np.zeros((h, w), bool)
    for i in range(1, n):
        x, y, cw, ch, area = st[i]
        if area > 0.015 * h * w and (x == 0 or y == 0 or x + cw == w or y + ch == h):
            found |= lab == i
    if not found.any():
        return found
    # the core stops short of the edge by about the distance tested: grow it back by that much
    grow = cv2.distanceTransform((~found).astype(np.uint8), cv2.DIST_L2, 5)
    found |= grow < reach * block
    # beyond the open ground, column by column (only for open ground in the upper half)
    upper = found.copy()
    n, lab, st, cent = cv2.connectedComponentsWithStats(found.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        if cent[i][1] > 0.5 * h:
            upper[lab == i] = False
    rows = np.where(upper.any(axis=0), h - 1 - np.argmax(upper[::-1], axis=0), -1)
    rows = cv2.medianBlur(rows.astype(np.float32).reshape(1, -1), 5).ravel() if w >= 5 else rows
    beyond = np.arange(h)[:, None] <= rows[None, :]
    out = found | beyond
    return out if out.mean() < 0.6 else found


def suggest_exclusions(
    rgb: np.ndarray, s: float = 1.0, *, field: ScaleField | None = None, analysis_side: int = 640
) -> list[Suggestion]:
    """Propose exclusion polygons for non-rock objects. ``rgb`` is the working copy (original * s).

    With the photo's scale ``field`` (original pixels), roads and open ground are found by
    :func:`open_ground`; without it, by a plainer test for smooth ground.
    """
    h, w = rgb.shape[:2]
    f = min(1.0, analysis_side / max(h, w))
    small = cv2.resize(rgb, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    hh, ss, vv = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    ycc = cv2.cvtColor(small, cv2.COLOR_RGB2YCrCb)
    cr, cb = ycc[..., 1].astype(int), ycc[..., 2].astype(int)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    tex = _local_std(gray, 9)
    tex_med = float(np.median(tex)) or 1.0
    smooth = tex < 0.45 * tex_med
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def clean(m: np.ndarray, close: int = 7) -> np.ndarray:
        kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close))
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, kc)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k5)
        return m.astype(bool)

    masks: dict[str, list[np.ndarray]] = {}
    hi_vis = ((hh >= 4) & (hh <= 45) & (ss >= 140) & (vv >= 130)) | (
        (hh >= 25) & (hh <= 45) & (ss >= 110) & (vv >= 160)
    )
    masks["hi_vis"] = _components(clean(hi_vis), 0.002)
    # skin: red hue, chroma, and very smooth (fingers in front of the lens are out of focus)
    skin = ((hh <= 12) | (hh >= 170)) & (cr >= 142) & (cb <= 128) & (ss >= 50) & (vv >= 50) & ~hi_vis
    skin &= _local_std(gray, 15) < 0.35 * tex_med
    masks["skin"] = _components(clean(skin, 11), 0.004)
    sky = (vv >= 170) & ((ss <= 40) | ((hh >= 90) & (hh <= 130))) & smooth
    masks["sky"] = _components(clean(sky), 0.01, touching_top=True)
    # smooth ground: a large, low-saturation area with almost no dark inter-rock shadows,
    # reaching the image border (roads and floors run out of the frame)
    g = gray.astype(np.float32)
    dark = (g < 0.6 * float(np.median(g))).astype(np.float32)
    shadow_density = cv2.blur(dark, (41, 41))
    ground = (shadow_density < 0.01) & (tex < 0.8 * tex_med) & (ss < 70) & ~hi_vis & ~skin & ~sky
    ground = cv2.morphologyEx(
        ground.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    )
    masks["smooth_ground"] = [c for c in _components(clean(ground, 15), 0.02) if _touches_border(c)]
    if field is not None:
        sh, sw = small.shape[:2]
        z = f * s  # small px per original px
        k_rows = field.k(sw / 2 / z, (np.arange(sh) + 0.5) / z) * z
        og = open_ground(small, k_rows) & ~hi_vis & ~skin
        masks.pop("smooth_ground")
        masks["open_ground"] = [c for c in _components(og, 0.01)]

    out: list[Suggestion] = []
    margin = max(2, round(0.006 * max(small.shape)))
    to_orig = f * s  # small px per original px
    for kind, comps in masks.items():
        for comp in comps:
            for poly in _to_polygons(comp, to_orig, margin):
                out.append(Suggestion(kind, _LABELS[kind], poly, float(comp.mean())))
    out.sort(key=lambda sgg: -sgg.area_frac)
    return out
