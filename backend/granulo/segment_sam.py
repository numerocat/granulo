"""SAM 2.1 engines: automatic masks (sam2-auto) and the hybrid engine (classical gaps + SAM outlines)."""

from __future__ import annotations

import os
import threading
import time
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import find_boundaries

from .segment import (
    VOID,
    ClassicalEngine,
    Engine,
    ProgressFn,
    SegmentationResult,
    Timer,
    _noop,
    band_tiles,
    file_key,
    file_sha256,
    fill_fragment_holes,
    gap_and_void_masks,
    merge_unsupported_boundaries,
    paint_candidates,
    preprocess_gray,
    register,
    relabel_sequential,
    remove_small,
    split_on_gaps,
)
from .settings import HF_CACHE

DEFAULT_MODEL = "facebook/sam2.1-hiera-small"
_LOCK = threading.Lock()
_CACHE: dict[str, tuple] = {}


def torch_available() -> tuple[bool, str]:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        return False, f"PyTorch/Transformers not installed ({exc})"
    return True, ""


def hf_snapshot(model_id: str) -> Path | None:
    """Folder holding a SAM 2 model: a local folder (a fine-tuned model saved with ``save_pretrained``) or the
    downloaded Hugging Face snapshot. None until the model has been downloaded."""
    local = Path(model_id)
    if local.is_dir():
        return local
    repo = HF_CACHE / ("models--" + model_id.replace("/", "--"))
    try:
        commit = (repo / "refs" / "main").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    snap = repo / "snapshots" / commit
    return snap if snap.is_dir() else None


class Sam2Weights:
    """Model identity for the engines built on SAM 2.1 (mixed into their Engine classes)."""

    model_param = "model_id"

    def model_key(self, params: dict) -> str:
        model_id = str(params.get("model_id") or DEFAULT_MODEL)
        snap = hf_snapshot(model_id)
        return (
            f"{model_id}@{snap.name}:{file_key(snap / 'model.safetensors')}" if snap is not None else model_id
        )

    def model_sha(self, params: dict) -> str:
        snap = hf_snapshot(str(params.get("model_id") or DEFAULT_MODEL))
        weights = snap / "model.safetensors" if snap is not None else None
        return file_sha256(weights) if weights is not None and weights.is_file() else ""


def load_sam2(model_id: str = DEFAULT_MODEL):
    """Load (and cache) the SAM 2.1 processor + model; downloads weights on first use."""
    with _LOCK:
        if model_id not in _CACHE:
            import torch
            from transformers import Sam2Model, Sam2Processor

            threads = int(os.environ.get("GRANULO_TORCH_THREADS", max(1, (os.cpu_count() or 2) // 2)))
            torch.set_num_threads(threads)
            from transformers.utils import logging as hf_logging

            hf_logging.set_verbosity_error()  # "sam2_video checkpoint into Sam2Model" is expected
            proc = Sam2Processor.from_pretrained(model_id, cache_dir=str(HF_CACHE))
            model = Sam2Model.from_pretrained(model_id, cache_dir=str(HF_CACHE)).eval()
            _CACHE[model_id] = (proc, model)
        return _CACHE[model_id]


class Sam2Predictor:
    def __init__(self, model_id: str = DEFAULT_MODEL):
        self.proc, self.model = load_sam2(model_id)
        self.emb = None

    def set_image(self, rgb: np.ndarray) -> None:
        import torch

        self.h, self.w = rgb.shape[:2]
        inputs = self.proc(images=Image.fromarray(rgb), return_tensors="pt")
        with torch.inference_mode():
            self.emb = self.model.get_image_embeddings(inputs["pixel_values"])
        self.orig = inputs["original_sizes"]

    def predict_points(
        self,
        points: np.ndarray,
        *,
        multimask: bool = True,
        batch: int = 64,
    ) -> list[list[tuple[np.ndarray, float, float]]]:
        """For each (x, y) prompt (image pixel coords): candidate masks as
        (256x256 float32 logits over the whole image, predicted IoU, stability), best IoU first.

        SAM 2 resizes the image to 1024x1024 without padding, so the low-res logits cover the whole
        image; ``mask_at(logits)`` upsamples one to image size.
        """
        import torch

        out: list[list[tuple[np.ndarray, float, float]]] = []
        pts = np.asarray(points, float).reshape(-1, 2)
        for i in range(0, len(pts), batch):
            chunk = pts[i : i + batch]
            enc = self.proc(
                input_points=[[[[float(x), float(y)]] for x, y in chunk]],
                input_labels=[[[1] for _ in chunk]],
                original_sizes=self.orig,
                return_tensors="pt",
            )
            with torch.inference_mode():
                res = self.model(
                    input_points=enc["input_points"],
                    input_labels=enc["input_labels"],
                    image_embeddings=self.emb,
                    multimask_output=multimask,
                )
            low = res.pred_masks[0].float()  # (n, m, 256, 256) logits
            iou = res.iou_scores[0].float()  # (n, m)
            hi_ = (low > 1.0).flatten(2).sum(2).float()
            lo_ = (low > -1.0).flatten(2).sum(2).float().clamp(min=1)
            stab = (hi_ / lo_).numpy()
            low_np = low.numpy()
            iou_np = iou.numpy()
            for j in range(low_np.shape[0]):
                order = np.argsort(-iou_np[j])
                out.append([(low_np[j, m], float(iou_np[j, m]), float(stab[j, m])) for m in order])
        return out

    def mask_at(self, logits: np.ndarray) -> np.ndarray:
        import cv2

        return cv2.resize(logits, (self.w, self.h), interpolation=cv2.INTER_LINEAR) > 0.0


def void_from_gaps(rgb: np.ndarray, roi: np.ndarray, k_map: np.ndarray, p: dict):
    from .segment import ClassicalEngine

    cp = ClassicalEngine().params({k: v for k, v in p.items() if k in ClassicalEngine.default_params})
    gray = preprocess_gray(rgb)
    gap, void, strength, _t = gap_and_void_masks(gray, roi, k_map, cp)
    return gap, void, strength


@register
class Sam2AutoEngine(Sam2Weights, Engine):
    name = "sam2-auto"
    label = "SAM 2.1 automatic masks"
    description = "Meta's Segment Anything 2.1 with a grid of point prompts. Slow on CPU."
    default_params = {
        "model_id": DEFAULT_MODEL,
        "points_per_crop": 32,
        "points_per_batch": 64,
        "crops_n_layers": 1,
        "pred_iou_thresh": 0.80,
        "stability_score_thresh": 0.88,
        "crops_nms_thresh": 0.7,
        "min_fragment_px": 12,
        "max_area_frac": 0.25,
        "gap_width_m": 0.06,
        "void_otsu": True,  # void rule of the classical engine, see there
    }

    def available(self):
        return torch_available()

    def segment(self, rgb, roi_mask, k_map, params=None, progress: ProgressFn | None = None):
        from transformers import pipeline

        p = self.params(params)
        progress = progress or _noop
        timer = Timer()
        roi = roi_mask.astype(bool)
        proc, model = load_sam2(p["model_id"])
        timer.mark("load")
        gen = pipeline("mask-generation", model=model, image_processor=proc.image_processor, device="cpu")
        res = gen(
            Image.fromarray(rgb),
            points_per_batch=p["points_per_batch"],
            points_per_crop=p["points_per_crop"],
            crops_n_layers=p["crops_n_layers"],
            pred_iou_thresh=p["pred_iou_thresh"],
            stability_score_thresh=p["stability_score_thresh"],
            crops_nms_thresh=p["crops_nms_thresh"],
        )
        timer.mark("sam")
        progress(0.8, "Masks generated")
        masks = [np.asarray(m, bool) for m in res["masks"]]
        scores = [float(s) for s in np.asarray(res["scores"]).ravel()]
        cands = []
        for m, s in zip(masks, scores, strict=False):
            ys, xs = np.nonzero(m)
            if ys.size == 0:
                continue
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            cands.append((int(y0), int(x0), m[y0:y1, x0:x1], s))
        max_area = p["max_area_frac"] * float(roi.sum())
        labels, kept = paint_candidates(cands, roi.shape, roi, max_area_px=max_area)
        _gap, void, strength = void_from_gaps(rgb, roi, k_map, p)
        labels = fill_fragment_holes(labels)
        labels, removed = remove_small(labels, p["min_fragment_px"])
        labels[void & (labels == 0)] = VOID
        labels[~roi] = 0
        labels = relabel_sequential(labels)
        timer.mark("cleanup")
        progress(1.0, "Done")
        return SegmentationResult(
            labels=labels,
            engine=self.name,
            params=p,
            timings=timer.total(),
            meta={"masks": len(masks), "kept": kept, "removed_small": removed},
            gap_strength=strength.astype(np.float32),
        )


@dataclass
class Prompt:
    x: float
    y: float
    area: float | None  # area of the classical proposal (px), None for grid points


def _row_scale(k_map: np.ndarray, roi: np.ndarray):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # rows without ROI pixels
        rows = np.where(roi.any(axis=1), np.nanmean(np.where(roi, k_map, np.nan), axis=1), np.nan)
    rows = np.where(np.isnan(rows), np.nanmean(k_map, axis=1), rows)
    h = k_map.shape[0]

    def k_at(y: float) -> float:
        return float(rows[int(np.clip(round(y), 0, h - 1))])

    return k_at


@register
class HybridEngine(Sam2Weights, Engine):
    name = "hybrid"
    revision = 2  # 2: second-pass prompts in rounds, within each tile's core
    label = "Hybrid (classical + SAM 2.1)"
    description = (
        "Default. Classical gap detection proposes rocks, SAM 2.1 outlines each one, and splits along "
        "rock texture are merged back."
    )
    default_params = {
        **ClassicalEngine.default_params,
        "void_otsu": True,  # see the classical engine
        "model_id": DEFAULT_MODEL,
        "min_obj_m": 0.05,
        "obj_px_target": 24.0,
        "target_side": 1024,
        "overlap": 0.15,
        "band_ratio": 1.6,
        "grid_spacing_factor": 2.5,
        "min_pred_iou": 0.70,
        "min_stability": 0.80,
        "max_area_frac": 0.25,
        "max_growth": 10.0,
        "keep_classical_frac": 0.7,
        "keep_classical_max_factor": 5.0,  # restore uncovered classical fragments up to (this x N_min)^2 px
        "second_pass": True,
        "pass2_min_radius": 0.5,  # x N_min: inscribed radius of unclaimed rock worth a new prompt
        "pass2_max_prompts": 120,  # per tile and round
        "pass2_rounds": 3,  # unclaimed rock left after a round gets new prompts, away from the spots tried
        "batch": 64,
    }

    def available(self):
        return torch_available()

    @staticmethod
    def _decode(predictor, t, prompts, p, gap, claimed, max_area_px, cands, reasons) -> None:
        """Decode SAM masks for prompts in tile ``t``; keep the best acceptable mask per prompt."""
        if not prompts:
            return
        h, w = gap.shape
        ch, cw = predictor.h, predictor.w
        n_min = float(p["min_fragment_px"])
        inner = (t.x0 > 0, t.y0 > 0, t.x1 < w, t.y1 < h)  # tile borders that are not image borders
        pts = np.array([(pr.x - t.x0 + 0.5, pr.y - t.y0 + 0.5) for pr in prompts])
        preds = predictor.predict_points(pts, multimask=True, batch=int(p["batch"]))
        for pr, options in zip(prompts, preds, strict=True):
            lx, ly = int(pr.x) - t.x0, int(pr.y) - t.y0
            chosen, why = None, None
            for logits, iou, stab in options:
                if iou < p["min_pred_iou"]:
                    why = why or "low_iou"
                    continue
                if stab < p["min_stability"]:
                    why = why or "unstable"
                    continue
                m = predictor.mask_at(logits)
                if not m[ly, lx]:
                    why = why or "misses_prompt"
                    continue
                area = int(m.sum())
                if area < 0.5 * n_min * n_min:
                    why = why or "tiny"
                    continue
                if area > max_area_px or (pr.area is not None and area > p["max_growth"] * pr.area):
                    why = why or "too_big"
                    continue
                chosen = (m, iou, stab)
                break
            if chosen is None:
                reasons[why or "none"] += 1
                continue
            m, iou, stab = chosen
            ys, xs = np.nonzero(m)
            by0, by1, bx0, bx1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
            truncated = (
                (inner[0] and bx0 == 0)
                or (inner[1] and by0 == 0)
                or (inner[2] and bx1 == cw)
                or (inner[3] and by1 == ch)
            )
            mcrop = m[by0:by1, bx0:bx1]
            gy0, gx0 = t.y0 + by0, t.x0 + bx0
            gy1, gx1 = gy0 + mcrop.shape[0], gx0 + mcrop.shape[1]
            gap_frac = float(gap[gy0:gy1, gx0:gx1][mcrop].mean())
            # masks spilling over dark gaps into neighbours are painted last
            score = iou * stab * (0.8 if truncated else 1.0) * (1.0 - min(gap_frac, 0.9)) ** 2
            cands.append((gy0, gx0, mcrop, score))
            claimed[gy0:gy1, gx0:gx1] |= mcrop

    @classmethod
    def _second_pass(cls, predictor, t, p, solid_c, gap, claimed, max_area_px, cands, reasons) -> int:
        """Prompt solid rock that no accepted mask covers yet, in rounds; returns the number of prompts.

        Where gaps are too narrow to see (far field), several rocks and the fines between them form one unclaimed
        blob whose distance map has a single peak, often between rocks. Each round marks the spots it tried, so
        the next round's peaks fall on the rest of the blob. Peaks are looked for in the tile's own core only:
        a tile larger than its core (low zoom) would otherwise spend the prompt cap on areas it does not own.
        """
        n_min = float(p["min_fragment_px"])
        sl = (slice(t.y0, t.y1), slice(t.x0, t.x1))
        core = np.zeros((t.y1 - t.y0, t.x1 - t.x0), bool)
        core[t.cy0 - t.y0 : t.cy1 - t.y0, t.cx0 - t.x0 : t.cx1 - t.x0] = True
        tried = np.zeros(core.shape, np.uint8)  # spots already prompted (cv2 draws into uint8)
        r_tried = max(3, int(round(0.5 * n_min)))
        total = 0
        for _ in range(max(1, int(p.get("pass2_rounds", 1)))):
            free = solid_c[sl] & ~claimed[sl] & (tried == 0)
            d = cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, 3)
            d[~core] = 0
            pk = peak_local_max(
                d,
                min_distance=max(3, int(round(0.75 * n_min))),
                threshold_abs=p["pass2_min_radius"] * n_min,
                exclude_border=False,
                num_peaks=int(p["pass2_max_prompts"]),
            )
            if not len(pk):
                break
            for y, x in pk:
                cv2.circle(tried, (int(x), int(y)), r_tried, 1, -1)
            extra = [Prompt(float(x + t.x0), float(y + t.y0), None) for y, x in pk]
            total += len(extra)
            cls._decode(predictor, t, extra, p, gap, claimed, max_area_px, cands, reasons)
        return total

    def segment(self, rgb, roi_mask, k_map, params=None, progress: ProgressFn | None = None):
        p = self.params(params)
        progress = progress or _noop
        timer = Timer()
        roi = roi_mask.astype(bool)
        h, w = roi.shape
        n_min = float(p["min_fragment_px"])

        cparams = {k: p[k] for k in ClassicalEngine.default_params}
        cres = ClassicalEngine().segment(rgb, roi, k_map, cparams, progress=lambda f, m: progress(0.2 * f, m))
        lab_c = cres.labels
        strength = cres.gap_strength
        gap = cres.gap_mask if cres.gap_mask is not None else np.zeros_like(roi)
        deep_void = cv2.dilate((lab_c == VOID).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        timer.mark("classical")

        # --- prompts -------------------------------------------------------------------
        frag_c = (lab_c > 0) & (lab_c != VOID)
        lab_i = np.where(frag_c, lab_c, 0).astype(np.int64)
        interior = frag_c & ~find_boundaries(lab_i, mode="inner")
        dist = cv2.distanceTransform(interior.astype(np.uint8), cv2.DIST_L2, 3)
        ids = np.unique(lab_i[frag_c])
        prompts: list[Prompt] = []
        if ids.size:
            pos = ndi.maximum_position(dist, labels=lab_i, index=ids)
            areas = ndi.sum(frag_c, lab_i, ids)
            prompts += [Prompt(float(x), float(y), float(a)) for (y, x), a in zip(pos, areas, strict=True)]
        unclaimed = roi & (lab_c == 0)
        d_un = cv2.distanceTransform(unclaimed.astype(np.uint8), cv2.DIST_L2, 3)
        step = max(4, int(round(p["grid_spacing_factor"] * n_min)))
        gy, gx = np.mgrid[step // 2 : h : step, step // 2 : w : step]
        keep = d_un[gy, gx] >= n_min / 2
        prompts += [Prompt(float(x), float(y), None) for x, y in zip(gx[keep], gy[keep], strict=True)]

        # --- SAM per perspective tile ---------------------------------------------------------
        tiles = band_tiles(
            roi,
            _row_scale(k_map, roi),
            target_side=int(p["target_side"]),
            min_obj_m=p["min_obj_m"],
            obj_px_target=p["obj_px_target"],
            overlap=p["overlap"],
            band_ratio=p["band_ratio"],
        )
        predictor = Sam2Predictor(p["model_id"])
        timer.mark("prompts+load")
        cands: list[tuple[int, int, np.ndarray, float]] = []
        reasons: Counter[str] = Counter()
        claimed = np.zeros_like(roi)
        solid_c = roi & ~gap
        max_area_px = p["max_area_frac"] * float(roi.sum())
        t_embed = t_decode = 0.0
        n_pass2 = 0
        for ti, t in enumerate(tiles):
            mine = [pr for pr in prompts if t.owns(pr.x, pr.y)]
            if not mine and not solid_c[t.cy0 : t.cy1, t.cx0 : t.cx1].any():
                continue
            t0 = time.perf_counter()
            predictor.set_image(np.ascontiguousarray(rgb[t.y0 : t.y1, t.x0 : t.x1]))
            t_embed += time.perf_counter() - t0
            t0 = time.perf_counter()
            self._decode(predictor, t, mine, p, gap, claimed, max_area_px, cands, reasons)
            if p["second_pass"]:
                n_pass2 += self._second_pass(
                    predictor, t, p, solid_c, gap, claimed, max_area_px, cands, reasons
                )
            t_decode += time.perf_counter() - t0
            progress(0.2 + 0.65 * (ti + 1) / len(tiles), f"SAM tile {ti + 1}/{len(tiles)}")
        timer.mark("sam")
        timer.marks["sam_embed"] = round(t_embed, 3)
        timer.marks["sam_decode"] = round(t_decode, 3)

        labels, kept = paint_candidates(
            cands,
            roi.shape,
            roi,
            max_area_px=p["max_area_frac"] * float(roi.sum()),
            min_area_px=0.5 * n_min * n_min,
        )
        labels, n_split = split_on_gaps(labels, deep_void, min_part_px=n_min * n_min)
        labels, merged = merge_unsupported_boundaries(
            labels, strength, max_support=p["merge_max_support"], min_solidity=p["merge_min_solidity"]
        )

        # classical fragments SAM did not cover: only small, compact ones (SAM is weakest on tiny
        # rocks; large uncovered classical "fragments" are usually fines beds or merged clusters)
        free = frag_c & (labels == 0)
        if ids.size:
            free_counts = ndi.sum(free, lab_i, ids)
            areas = ndi.sum(frag_c, lab_i, ids)
            small = areas <= (p["keep_classical_max_factor"] * n_min) ** 2
            add = ids[(free_counts >= p["keep_classical_frac"] * np.maximum(areas, 1)) & small]
            if add.size:
                from skimage.measure import regionprops

                sub = np.where(np.isin(lab_i, add), lab_i, 0)
                add = np.array([rp.label for rp in regionprops(sub) if rp.solidity >= 0.85], dtype=np.int64)
            if add.size:
                nxt = int(labels[labels != VOID].max()) + 1
                lut = np.zeros(int(lab_i.max()) + 1, np.uint32)
                lut[add] = np.arange(nxt, nxt + add.size, dtype=np.uint32)
                new = lut[lab_i]
                sel = free & (new > 0)
                labels[sel] = new[sel]
        labels = fill_fragment_holes(labels)
        labels, removed = remove_small(labels, n_min)
        labels[(lab_c == VOID) & (labels == 0)] = VOID
        labels[~roi] = 0
        labels = relabel_sequential(labels)
        timer.mark("cleanup")
        progress(1.0, "Done")
        return SegmentationResult(
            labels=labels,
            engine=self.name,
            params=p,
            timings=timer.total(),
            meta={
                "tiles": len(tiles),
                "prompts": len(prompts),
                "prompts_pass2": n_pass2,
                "sam_candidates": len(cands),
                "sam_masks_kept": kept,
                "sam_rejected": dict(reasons),
                "split": n_split,
                "merged": merged,
                "removed_small": removed,
                "classical_fragments": int(ids.size),
            },
            gap_strength=strength,
        )
