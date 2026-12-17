"""Compare the detection engines.

  photos     run engines on photos, save the overlays, time and memory of each run
  synthetic  accuracy of P50 and P80 on synthetic piles whose size distribution is known

  uv run --extra cellpose python scripts/compare_engines.py photos hand2.png img.png --out results
  uv run python scripts/compare_engines.py synthetic --engines classical,hybrid --seeds 0 1 2

Photos without scale objects get an assumed scale (--k-top/--k-bottom, px/m on the top and bottom rows).
Synthetic rocks are simpler than real ones: use the synthetic numbers to catch regressions, not as real accuracy.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import psutil

from granulo.imaging import load_image, render_overlay, working_copy
from granulo.pipeline import measure, prepare, segment
from granulo.psd import compute_results
from granulo.scale import ScaleRef, detect_spheres, fit_scale_field, sphere_ref
from granulo.segment import get_engine, remove_small
from granulo.settings import Settings
from granulo.synth import make_pile


class PeakMemory:
    """Peak resident memory of this process while the block runs (sampled every 50 ms)."""

    def __enter__(self):
        self.proc = psutil.Process()
        self.base = self.peak = self.proc.memory_info().rss
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def _sample(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(0.05)

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()

    @property
    def added_mb(self) -> float:
        return (self.peak - self.base) / 2**20


def run_photos(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in args.images:
        img = load_image(path)
        work, s = working_copy(img.rgb, args.max_side)
        refs = [
            ScaleRef("manual", img.width / 2, 0, args.k_top),
            ScaleRef("manual", img.width / 2, img.height - 1, args.k_bottom),
        ]
        k_map = fit_scale_field(refs, image_shape=(img.height, img.width)).scaled(s).k_map(*work.shape[:2])
        roi = np.ones(work.shape[:2], bool)
        stem = Path(path).stem
        cv2.imwrite(str(out / f"{stem}__input.jpg"), cv2.cvtColor(work, cv2.COLOR_RGB2BGR))
        for spec in args.engines.split(","):
            # "cellpose:cpsam_v2" runs the cellpose engine with that model
            name, _, model = spec.strip().partition(":")
            params = {"model": model} if model else {}
            tag = spec.strip().replace(":", "-")
            engine = get_engine(name)
            row = {"image": stem, "engine": spec.strip(), "size": f"{work.shape[1]}x{work.shape[0]}"}
            ok, why = engine.available()
            if not ok:
                print(f"[skip] {stem} {spec}: {why}", flush=True)
                rows.append({**row, "error": why})
                continue
            print(f"[run ] {stem} {spec} ...", flush=True)
            t0 = time.perf_counter()
            try:
                with PeakMemory() as mem:
                    res = engine.segment(work, roi, k_map, params)
                dt = time.perf_counter() - t0
                row.update(seconds=round(dt, 1), added_ram_mb=round(mem.added_mb), fragments=res.n_fragments)
                overlay = render_overlay(work, res.labels, roi=roi)
                cv2.imwrite(str(out / f"{stem}__{tag}.jpg"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
                np.save(out / f"{stem}__{tag}.labels.npy", res.labels)
                print(f"[done] {stem} {spec}: {dt:.1f}s, {res.n_fragments} fragments", flush=True)
            except Exception as exc:  # noqa: BLE001 - keep going with the other engines
                row["error"] = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
            rows.append(row)
            (out / "results.json").write_text(json.dumps(rows, indent=2, default=str))

    print("\n| image | engine | size | seconds | added RAM (MB) | fragments | note |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(
            f"| {r['image']} | {r['engine']} | {r['size']} | {r.get('seconds', '')} | "
            f"{r.get('added_ram_mb', '')} | {r.get('fragments', '')} | {r.get('error', '')} |"
        )


def _error(results, q: str, truth: float) -> float | None:
    s = results.sizes.get(q)
    if s is None or s.value is None:
        return None
    return round(100.0 * (s.value / truth - 1.0), 1)


def run_synthetic(args) -> None:
    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    rows = []
    for seed in args.seeds:
        pile = make_pile(args.width, args.height, seed=seed)
        t50, t80 = pile.truth_at(0.5), pile.truth_at(0.8)
        refs = [
            sphere_ref(c.cx, c.cy, c.minor, 0.25, major_px=c.major, angle=c.angle, source="auto")
            for c in detect_spheres(pile.rgb, "magenta", max_count=2)
        ]
        # the true outlines show what measuring loses even with perfect detection
        base = Settings()
        prep = prepare(pile.rgb, refs, None, base)
        labels, _ = remove_small(pile.labels, base.segmentation.min_fragment_px)
        r = compute_results([measure(labels, prep.roi, prep.k_map, base).psd], base, with_band=False)
        rows.append(
            {
                "seed": seed,
                "engine": "true outlines",
                "P50": _error(r, "P50", t50),
                "P80": _error(r, "P80", t80),
                "seconds": 0.0,
                "fragments": len(pile.sizes_m),
            }
        )
        for name in engines:
            st = Settings.model_validate({"segmentation": {"engine": name}})
            prep = prepare(pile.rgb, refs, None, st)
            t0 = time.perf_counter()
            seg = segment(prep, st)
            dt = time.perf_counter() - t0
            r = compute_results([measure(seg.labels, prep.roi, prep.k_map, st).psd], st, with_band=False)
            rows.append(
                {
                    "seed": seed,
                    "engine": name,
                    "P50": _error(r, "P50", t50),
                    "P80": _error(r, "P80", t80),
                    "seconds": round(dt, 1),
                    "fragments": seg.n_fragments,
                }
            )
        print(f"seed {seed}: true P50 {1000 * t50:.0f} mm, P80 {1000 * t80:.0f} mm", flush=True)

    def fmt(v):
        return "n/a" if v is None else f"{v:+.1f} %"

    print("\n| Seed | Engine | P50 error | P80 error | Fragments | Time |")
    print("|---:|---|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['seed']} | {r['engine']} | {fmt(r['P50'])} | {fmt(r['P80'])} | {r['fragments']} | {r['seconds']:.0f} s |"
        )
    print("\nMean absolute error:")
    for name in ["true outlines", *engines]:
        for q in ("P50", "P80"):
            vals = [abs(r[q]) for r in rows if r["engine"] == name and r[q] is not None]
            print(f"  {name:<14} {q}: " + (f"{np.mean(vals):.1f} %" if vals else "n/a"))
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("photos", help="overlays, time and memory per engine on real photos")
    p.add_argument("images", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--engines", default="classical,hybrid,sam2-auto,cellpose:cpsam_v2")
    p.add_argument("--k-top", type=float, default=100.0)
    p.add_argument("--k-bottom", type=float, default=600.0)
    p.add_argument("--max-side", type=int, default=2048)
    p.set_defaults(run=run_photos)
    s = sub.add_parser("synthetic", help="P50/P80 errors on synthetic piles with a known distribution")
    s.add_argument("--engines", default="classical,hybrid")
    s.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    s.add_argument("--width", type=int, default=1600)
    s.add_argument("--height", type=int, default=1200)
    s.add_argument("--out", help="also write the rows as JSON")
    s.set_defaults(run=run_synthetic)
    args = ap.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
