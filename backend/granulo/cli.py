"""Command line: ``granulo analyze``, ``granulo serve``, ``granulo worker`` and dataset tools."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
import typer

app = typer.Typer(
    help="Granulo: rock fragmentation (particle-size distribution) from photos.", no_args_is_help=True
)


@app.callback()
def _main() -> None:
    """Granulo: rock fragmentation (particle-size distribution) from photos."""
    import sys

    # Windows consoles and pipes default to a legacy code page: never crash on a symbol
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")


models_app = typer.Typer(help="Trained detection models (models/custom).", no_args_is_help=True)
app.add_typer(models_app, name="models")
train_app = typer.Typer(
    help="Train a detection model on your own photos (see training/README.md).", no_args_is_help=True
)
app.add_typer(train_app, name="train")


@models_app.command("list")
def models_list() -> None:
    """List the detection engines and trained models, and whether each can run."""
    from .segment import list_engines

    for e in list_engines():
        state = "ready" if e["available"] else "cannot run"
        typer.echo(f"{e['name']:<32} {state:<11} {e['label']}")
        if not e["available"]:
            typer.echo(f"{'':<32} {e['unavailable_reason']}")


@models_app.command("register")
def models_register(
    weights: Annotated[
        Path, typer.Argument(help="A run folder from the training kit (holds run.json), or a weights file")
    ],
    name: Annotated[
        str | None, typer.Option(help="Folder name; the app lists the model as custom:<name> [run: its name]")
    ] = None,
    label: Annotated[str | None, typer.Option(help="Name shown in the app")] = None,
    engine: Annotated[str, typer.Option(help="Built-in engine that runs the weights")] = "cellpose",
    description: Annotated[str, typer.Option(help="One or two sentences shown under the engine list")] = "",
    photo_type: Annotated[
        str, typer.Option(help="Photos it was trained on: handheld, bucket, drone...")
    ] = "",
    param: Annotated[
        list[str] | None, typer.Option(help="Engine setting the model needs, as key=value (repeatable)")
    ] = None,
    training: Annotated[
        Path | None, typer.Option(help="JSON file recording how the model was trained")
    ] = None,
    replace: Annotated[bool, typer.Option(help="Overwrite a model with the same name")] = False,
) -> None:
    """Copy trained weights into models/custom/<name>/ and describe them in model.json."""
    from .segment_cellpose import register_model
    from .training import DatasetError, register_run

    if weights.is_dir():
        try:
            eng = register_run(
                weights,
                name=name,
                label=label,
                description=description,
                photo_type=photo_type,
                replace=replace,
            )
        except (DatasetError, ValueError, FileExistsError, FileNotFoundError) as exc:
            typer.echo(f"Not registered: {exc}", err=True)
            raise typer.Exit(1) from exc
        _registered(eng)
        return
    if not name or not label:
        raise typer.BadParameter("a weights file needs --name and --label", param_hint="--name/--label")
    params: dict = {}
    for item in param or []:
        key, sep, raw = item.partition("=")
        if not sep or not key:
            raise typer.BadParameter(f"'{item}' is not key=value", param_hint="--param")
        try:
            params[key] = json.loads(raw)
        except json.JSONDecodeError:
            params[key] = raw
    record = json.loads(training.read_text(encoding="utf-8")) if training else {}
    try:
        eng = register_model(
            weights,
            name,
            label,
            engine=engine,
            description=description,
            photo_type=photo_type,
            params=params,
            training=record,
            replace=replace,
        )
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        typer.echo(f"Not registered: {exc}", err=True)
        raise typer.Exit(1) from exc
    _registered(eng)


def _registered(eng) -> None:
    typer.echo(f"Registered {eng.name} ({eng.label}) in {eng.folder}")
    ok, why = eng.available()
    if not ok:
        typer.echo(f"It cannot run yet: {why}", err=True)
        raise typer.Exit(1)
    typer.echo("Choose it as the detection engine in Settings, or for one photo in its Detect step.")


@models_app.command("check")
def models_check(name: Annotated[str, typer.Argument(help="Model name, with or without 'custom:'")]) -> None:
    """Check that a trained model can run and that its weights are the ones model.json describes."""
    from .segment import EngineError
    from .segment_cellpose import PREFIX, find

    eng = find(name if name.startswith(PREFIX) else PREFIX + name)
    if eng is None:
        typer.echo(f"There is no model named '{name}' in models/custom.", err=True)
        raise typer.Exit(1)
    try:
        eng.verify()
    except EngineError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    assert eng.card is not None
    typer.echo(f"{eng.name} is ready: {eng.label}, weights SHA-256 {eng.card.sha256[:16]}")


def _scale_refs(rgb, sphere, sphere_color, lines, refs, aruco):
    from .scale import ScaleRef, detect_aruco, detect_spheres, line_ref, sphere_ref

    out = []
    if sphere:
        cands = detect_spheres(rgb, sphere_color, max_count=4)
        if not cands:
            raise typer.BadParameter(f"No {sphere_color} scale balls were found in the photo.")
        out += [
            sphere_ref(c.cx, c.cy, c.minor, sphere, major_px=c.major, angle=c.angle, source="auto")
            for c in cands
        ]
    for spec in lines or []:
        x1, y1, x2, y2, length = (float(v) for v in spec.split(","))
        out.append(line_ref(x1, y1, x2, y2, length))
    for spec in refs or []:
        x, y, k = (float(v) for v in spec.split(","))
        out.append(ScaleRef("manual", x, y, k))
    if aruco:
        out += detect_aruco(rgb, aruco)
    return out


@app.command()
def analyze(
    image: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Photo of the blasted rock")],
    out: Annotated[Path, typer.Option(help="Output folder")] = Path("granulo-out"),
    sphere: Annotated[
        float | None, typer.Option(help="Scale-ball diameter in metres (balls auto-detected)")
    ] = None,
    sphere_color: Annotated[
        str, typer.Option(help="Ball colour: magenta, blue, orange, red, yellow, green")
    ] = "magenta",
    line: Annotated[
        list[str] | None, typer.Option(help="Known length: x1,y1,x2,y2,length_m (pixels of the photo)")
    ] = None,
    ref: Annotated[list[str] | None, typer.Option(help="Manual scale point: x,y,k (k in px/m)")] = None,
    aruco: Annotated[
        float | None, typer.Option(help="ArUco marker side in metres (markers auto-detected)")
    ] = None,
    engine: Annotated[
        str | None, typer.Option(help="Segmentation engine (default from settings: hybrid)")
    ] = None,
    roi: Annotated[
        Path | None, typer.Option(help="JSON with include/exclude polygons (photo pixels)")
    ] = None,
    settings_file: Annotated[
        Path | None, typer.Option("--settings", help="TOML/JSON settings overrides")
    ] = None,
) -> None:
    """Analyse one photo and write the outlines, the grading curve, the fragments and the results.

    Without scale options, the scale objects are searched for in the photo (two magenta balls by default); when
    there are none, the default scale is used. Without --roi, what is clearly not rock is left out.
    """
    from .export import Units
    from .imaging import RoiSpec, encode_jpeg, load_image, render_overlay, suggest_exclusions, working_copy
    from .pipeline import PipelineError, measure, prepare, segment, size_values
    from .psd import compute_results
    from .report import chart_view
    from .services import default_scale_refs, default_scale_text, results_dict, scale_objects
    from .settings import effective_settings

    overrides: dict = {}
    if settings_file:
        if settings_file.suffix.lower() == ".json":
            overrides = json.loads(settings_file.read_text())
        else:
            import tomllib

            overrides = tomllib.loads(settings_file.read_text())
    if engine:
        overrides.setdefault("segmentation", {})["engine"] = engine
    st = effective_settings(overrides)

    img = load_image(image)
    refs = _scale_refs(img.rgb, sphere, sphere_color, line, ref, aruco)
    if not refs:  # as in the web app: the scale objects in the photo, else the default scale
        refs, what = scale_objects(img.rgb, st.scale)
        if refs:
            typer.echo(f"Found {len(refs)} scale reference(s) in the photo ({what}).")
        elif st.scale.use_default:
            h, w = img.rgb.shape[:2]
            refs = default_scale_refs(w, h, st.scale)
            none = f"No {what} found: using" if what else "Using"
            msg = f"{none} {default_scale_text(st.scale)}. The sizes are only as good as this assumption."
            typer.secho(msg, fg=typer.colors.YELLOW)
    if roi:
        roi_spec = RoiSpec.from_dict(json.loads(roi.read_text()))
    else:
        small, s = working_copy(img.rgb, 1600)
        found = suggest_exclusions(small, s)
        roi_spec = RoiSpec(exclude=[sg.polygon for sg in found])
        if found:
            labels = "; ".join(sorted({sg.label for sg in found}))
            typer.echo(f"Left out of the analysis area: {len(found)} area(s) ({labels}).")
    try:
        prep = prepare(img.rgb, refs, roi_spec, st)
    except PipelineError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(2) from exc
    typer.echo(
        f"Scale: {len(refs)} reference(s), k = {prep.field_orig.a:.1f} px/m at the origin "
        f"({prep.field_orig.model}); engine: {st.segmentation.engine}"
    )

    def progress(frac: float, msg: str) -> None:
        typer.echo(f"  {frac:5.0%}  {msg}")

    seg = segment(prep, st, progress)
    m = measure(seg.labels, prep.roi, prep.k_map, st)
    from .pipeline import mle_inputs

    res = compute_results([m.psd], st, fragments=mle_inputs([m], st))

    out.mkdir(parents=True, exist_ok=True)
    vals = size_values(m, st)
    lo, hi = (min(vals.values()), max(vals.values())) if vals else (0, 1)
    ov = render_overlay(prep.rgb, seg.labels, roi=prep.roi, values=vals, value_range=(lo, hi))
    (out / "overlay.jpg").write_bytes(encode_jpeg(ov))
    np.savez_compressed(out / "labels.npz", labels=seg.labels, roi=prep.roi)
    with (out / "fragments.csv").open("w", newline="") as f:
        rows = m.fragments.to_rows()
        if rows:
            wr = csv.DictWriter(f, fieldnames=[*rows[0].keys(), "ht_weight"])
            wr.writeheader()
            for r, wv in zip(rows, m.weights, strict=True):
                wr.writerow({**r, "ht_weight": float(wv)})
    with (out / "curve.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["size_mm", "passing_pct", "measured"])
        for x, p, ms in zip(res.curve.sizes, res.curve.passing, res.curve.measured, strict=True):
            wr.writerow([f"{x * 1000:.3f}", "" if not np.isfinite(p) else f"{100 * p:.2f}", int(ms)])
    chart, _ = chart_view(
        {
            "project": {"name": image.stem},
            "results": results_dict(res),
            "reference": [],
            "settings": st.model_dump(mode="json"),
        },
        Units(st.report.units),
    )
    (out / "grading-curve.svg").write_text(chart, encoding="utf-8")
    payload = {
        "image": str(image),
        "settings": st.model_dump(),
        "scale": prep.field_orig.to_dict(),
        "quality": prep.quality.to_dict(),
        "segmentation": {
            "engine": seg.engine,
            "fragments": seg.n_fragments,
            "timings": seg.timings,
            "meta": seg.meta,
        },
        "warnings": prep.warnings + res.warnings,
        "results": res.to_dict(),
    }
    (out / "results.json").write_text(json.dumps(payload, indent=2, default=float))

    typer.echo(
        f"\n{seg.n_fragments} fragments, {m.psd.n_interior} whole; X_min = "
        f"{(res.curve.x_min or 0) * 1000:.0f} mm"
    )
    for k, v in {**res.sizes, "Mean size": res.mean}.items():
        txt = "-" if v.value is None else f"{v.value * 1000:8.0f} mm  ({v.source})"
        typer.echo(f"  {k:<10} {txt}")
    if res.fines.value is not None:
        under = f"under {st.report.fines_m * 1000:g} mm, {res.fines.source}"
        typer.echo(f"  {'Fines':<10} {res.fines.value * 100:8.1f} %   ({under})")
    for key, fit in res.fits.items():
        flag = "*" if key == res.primary else " "
        if fit.success:
            typer.echo(
                f" {flag}{fit.name:<24} R2 {fit.r2:6.3f}  RMSE {fit.rmse * 100:5.2f} %  "
                + ", ".join(f"{p}={v:.4g}" for p, v in fit.params.items())
            )
        else:
            typer.echo(f" {flag}{fit.name:<24} not fitted: {fit.message}")
    for w in prep.warnings + res.warnings:
        typer.secho(f"! {w}", fg=typer.colors.YELLOW)
    typer.echo(f"\nWritten to {out.resolve()}")


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Bind address (127.0.0.1 = this computer only)")] = "127.0.0.1",
    port: Annotated[int, typer.Option()] = 8000,
    with_worker: Annotated[bool, typer.Option(help="Also start the analysis worker process")] = True,
    open_browser: Annotated[
        bool, typer.Option("--open", help="Open the app in the browser once it is ready")
    ] = False,
) -> None:
    """Start the web app (API + UI) and, by default, the background analysis worker."""
    import subprocess
    import sys

    import uvicorn

    from .settings import FRONTEND_DIST

    if not (FRONTEND_DIST / "index.html").exists():
        typer.secho(
            "The web pages are not built (frontend/dist is missing): only the API will work. "
            "Build them with: cd frontend, npm ci, npm run build.",
            fg=typer.colors.YELLOW,
        )
    if open_browser:
        _open_when_ready(f"http://127.0.0.1:{port}")
    proc = None
    if with_worker:
        proc = subprocess.Popen([sys.executable, "-m", "granulo.cli", "worker"])
    try:
        uvicorn.run("granulo.api:app", host=host, port=port, log_level="info")
    finally:
        if proc is not None:
            proc.terminate()


def _open_when_ready(url: str) -> None:
    """Open the browser at ``url`` as soon as the server answers (in the background)."""
    import threading
    import time
    import urllib.request
    import webbrowser

    def wait() -> None:
        for _ in range(240):
            try:
                urllib.request.urlopen(f"{url}/api/v1/health", timeout=1)
            except OSError:
                time.sleep(0.5)
                continue
            webbrowser.open(url)
            return

    threading.Thread(target=wait, daemon=True).start()


@app.command()
def worker(
    once: Annotated[bool, typer.Option(help="Process the queue until empty, then exit")] = False,
) -> None:
    """Run the background analysis worker (one job at a time)."""
    from .worker import run_worker

    run_worker(once=once)


@app.command("export-dataset")
def export_dataset_cmd(
    out: Annotated[Path | None, typer.Option(help="Folder to write [default: training/data/export]")] = None,
    project: Annotated[
        list[str] | None, typer.Option(help="Project name or number (repeatable); default: every project")
    ] = None,
    edited_only: Annotated[bool, typer.Option(help="Only photos whose outlines were edited")] = False,
    coco: Annotated[bool, typer.Option(help="Also write the outlines as COCO polygons")] = True,
) -> None:
    """Export the outlines of analysed photos as training data (images, masks, COCO) for training/."""
    from sqlmodel import Session

    from .db import init_db
    from .settings import DATA_DIR, ROOT
    from .storage import Storage
    from .training import DatasetError, export_dataset, plural

    out = out or ROOT / "training" / "data" / "export"
    eng = init_db()
    with Session(eng) as session:
        try:
            d = export_dataset(
                session,
                Storage(DATA_DIR),
                out,
                projects=project,
                edited_only=edited_only,
                coco=coco,
                log=typer.echo,
            )
        except DatasetError as exc:
            typer.echo(f"Not exported: {exc}", err=True)
            raise typer.Exit(1) from exc
    items = d["items"]
    n_frag = sum(i["fragments"] for i in items)
    typer.echo(f"Exported {plural(len(items), 'photo')} ({plural(n_frag, 'fragment')}) to {out}")
    unedited = sum(1 for i in items if not i["edit_revisions"])
    if unedited:
        verb = "has" if unedited == 1 else "have"
        typer.echo(
            f"{unedited} of them {verb} outlines nobody edited: a model learns their mistakes too. "
            "Review them in the app, or export with --edited-only."
        )
    typer.echo(f'Next: uv run granulo train tiles "{out}" --zip')


@train_app.command("tiles")
def train_tiles(
    export: Annotated[Path, typer.Argument(help="Folder written by granulo export-dataset")],
    out: Annotated[Path | None, typer.Option(help="Tile folder [default: training/data/tiles]")] = None,
    tile: Annotated[int, typer.Option(help="Tile side in pixels")] = 512,
    zoom: Annotated[
        float, typer.Option(help="Resample the photos first; the model then runs at this zoom in the app")
    ] = 1.0,
    min_area: Annotated[float, typer.Option(help="Share of a tile inside the analysis area")] = 0.9,
    min_outlined: Annotated[float, typer.Option(help="Share of a tile's rock that must be outlined")] = 0.5,
    min_fragments: Annotated[int, typer.Option(help="Fragments a tile must hold")] = 5,
    val: Annotated[float, typer.Option(help="Share of photos kept for validation")] = 0.2,
    split_by: Annotated[str, typer.Option(help="Validation unit: photo or project")] = "photo",
    seed: Annotated[int, typer.Option(help="Seed of the validation draw")] = 0,
    zip_tiles_too: Annotated[
        bool, typer.Option("--zip", help="Also write <out>.zip, to upload to Colab or Kaggle")
    ] = False,
) -> None:
    """Cut training and validation tiles from an export (step 3 of training/README.md)."""
    import shutil

    from .settings import ROOT
    from .training import DatasetError, plural, prepare_tiles, zip_tiles

    if split_by not in ("photo", "project"):
        raise typer.BadParameter("use photo or project", param_hint="--split-by")
    out = out or ROOT / "training" / "data" / "tiles"
    try:
        doc = prepare_tiles(
            export,
            out,
            tile=tile,
            zoom=zoom,
            min_area=min_area,
            min_outlined=min_outlined,
            min_fragments=min_fragments,
            val=val,
            split_by=split_by,
            seed=seed,
        )
    except DatasetError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    shutil.copy2(ROOT / "training" / "cellpose_train.py", out / "cellpose_train.py")

    c, sk = doc["counts"], doc["skipped"]
    for split, title in (("train", "Training"), ("val", "Validation")):
        typer.echo(
            f"{title}: {plural(c[split]['tiles'], 'tile')} ({plural(c[split]['fragments'], 'fragment')}) "
            f"from {plural(c[split]['photos'], 'photo')}."
        )
    typer.echo(
        f"Left out: {plural(sk['outside_area'], 'tile')} mostly outside the analysis area, "
        f"{sk['rock_not_outlined']} with too much rock not outlined, {sk['few_fragments']} with too few fragments."
    )
    if doc["diameter_px"]:
        d = doc["diameter_px"]
        typer.echo(
            f"Fragment diameters in the tiles: {d['p5']:.0f} / {d['p50']:.0f} / {d['p95']:.0f} px (5/50/95 %)."
        )
    if zip_tiles_too:
        dest = out.with_suffix(".zip")
        zip_tiles(out, dest)
        typer.echo(f"Wrote {dest} ({dest.stat().st_size / 1e6:.0f} MB): upload it to the notebook.")
    typer.echo("Next: train with training/train_cellpose.ipynb (GPU) or training/train_local.py.")


@train_app.command("evaluate")
def train_evaluate(
    tiles: Annotated[Path, typer.Argument(help="Tile folder written by granulo train tiles")],
    model: Annotated[
        list[str] | None,
        typer.Option(
            help="Model to run (repeatable): a run folder, custom:<name>, a weights file or cpsam_v2"
        ),
    ] = None,
    pred: Annotated[
        list[Path] | None,
        typer.Option(help="Folder of <tile>_pred.png masks predicted elsewhere (repeatable)"),
    ] = None,
    split: Annotated[str, typer.Option(help="Tiles to score: val or train")] = "val",
    out: Annotated[Path | None, typer.Option(help="Output folder [default: <tiles>/evaluation]")] = None,
    iou: Annotated[float, typer.Option(help="Overlap (IoU) for a match")] = 0.5,
) -> None:
    """Score models on the validation tiles: AP, F1 and size errors (step 5 of training/README.md)."""
    from .segment import EngineError
    from .training import DatasetError, evaluate, report_markdown

    try:
        doc = evaluate(tiles, model or [], pred_dirs=pred or [], split=split, out=out, threshold=iou)
    except (DatasetError, EngineError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(report_markdown(doc))


@app.command("synth")
def synth_cmd(
    out: Annotated[Path, typer.Option()] = Path("data/synth"),
    seed: Annotated[int, typer.Option()] = 0,
    xc: Annotated[float, typer.Option(help="Rosin-Rammler characteristic size (m)")] = 0.35,
    n: Annotated[float, typer.Option(help="Rosin-Rammler uniformity")] = 1.2,
) -> None:
    """Write a synthetic muckpile photo with a known size distribution (for testing)."""
    from .synth import make_pile

    pile = make_pile(seed=seed, xc=xc, n=n)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / f"synth_{seed}.png"), cv2.cvtColor(pile.rgb, cv2.COLOR_RGB2BGR))
    np.save(out / f"synth_{seed}_labels.npy", pile.labels)
    typer.echo(
        f"synth_{seed}.png: P50 {pile.truth_at(0.5) * 1000:.0f} mm, P80 {pile.truth_at(0.8) * 1000:.0f} mm"
    )


if __name__ == "__main__":
    app()
