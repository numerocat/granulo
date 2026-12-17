"""Draw scale balls into a photo at an assumed scale, for demonstrations.

The balls are drawn, not photographed: the sizes measured with them are only as right as the scale assumed
here. Each ball is a shaded matte sphere of diameter D (default 0.25 m) whose width in pixels is D*k(y), with
the scale k changing linearly from ``--k-top`` on the top row to ``--k-bottom`` on the bottom row (px/m).

    uv run python scripts/draw_scale_balls.py photo.png photo_with_balls.png --ball 560,380 --ball 655,860

The defaults (100 px/m on the top row, 600 px/m on the bottom row) match the app's default scale on a
1448 px wide photo.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import typer

from granulo.imaging import load_image

# the fluorescent magenta of the synthetic piles (granulo.synth)
MAGENTA = np.array([232, 36, 168], np.float32)
LIGHT = np.array([-0.45, -0.55, 0.70])  # sun from the upper left
LIGHT = LIGHT / np.linalg.norm(LIGHT)

app = typer.Typer(add_completion=False)


def k_at(y: float, height: int, k_top: float, k_bottom: float) -> float:
    return k_top + (k_bottom - k_top) * y / (height - 1)


def draw_ball(img: np.ndarray, cx: float, cy: float, d_px: float) -> None:
    """A matte sphere with a soft contact shadow, anti-aliased, drawn in place (float32 RGB, 0-255)."""
    h, w = img.shape[:2]
    r = d_px / 2
    pad = int(np.ceil(r * 1.6)) + 2
    x0, x1 = max(0, int(cx - pad)), min(w, int(cx + pad) + 1)
    y0, y1 = max(0, int(cy - pad)), min(h, int(cy + pad) + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    patch = img[y0:y1, x0:x1]

    # contact shadow: a soft dark ellipse to the lower right, under the ball
    sx, sy = cx + 0.28 * r, cy + 0.42 * r
    q = ((xx - sx) / (1.05 * r)) ** 2 + ((yy - sy) / (0.75 * r)) ** 2
    shadow = np.clip(1.25 - q, 0, 1) ** 1.5
    patch *= (1 - 0.55 * shadow)[..., None]

    # the ball: Lambert shading with a little ambient light, edge anti-aliased over one pixel
    dx, dy = (xx - cx) / r, (yy - cy) / r
    d2 = dx**2 + dy**2
    nz = np.sqrt(np.clip(1 - d2, 0, 1))
    lambert = np.clip(dx * LIGHT[0] + dy * LIGHT[1] + nz * LIGHT[2], 0, 1)
    shade = 0.42 + 0.78 * lambert
    ball = np.clip(MAGENTA[None, None, :] * shade[..., None], 0, 255)
    alpha = np.clip(r - np.sqrt(d2) * r + 0.5, 0, 1)[..., None]
    patch[:] = patch * (1 - alpha) + ball * alpha


@app.command()
def main(
    photo: Path = typer.Argument(..., help="Photo to draw into (any format the app reads)"),
    out: Path = typer.Argument(..., help="Output PNG"),
    ball: list[str] = typer.Option(..., "--ball", help="Ball centre in pixels, x,y (repeat for each ball)"),
    k_top: float = typer.Option(100.0, help="Scale on the top row, px/m"),
    k_bottom: float = typer.Option(600.0, help="Scale on the bottom row, px/m"),
    diameter_m: float = typer.Option(0.25, help="Ball diameter, m"),
) -> None:
    img = load_image(photo.read_bytes())
    rgb = img.rgb.astype(np.float32)
    for spec in ball:
        x, y = (float(v) for v in spec.split(","))
        d = diameter_m * k_at(y, img.height, k_top, k_bottom)
        draw_ball(rgb, x, y, d)
        typer.echo(f"Ball at ({x:.0f}, {y:.0f}): {d:.1f} px across (k = {d / diameter_m:.1f} px/m)")
    rgb = np.clip(np.round(rgb), 0, 255).astype(np.uint8)  # pixels away from the balls keep their values
    out.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise typer.Exit(1)
    out.write_bytes(buf.tobytes())
    typer.echo(f"Wrote {out} ({img.width}x{img.height})")


if __name__ == "__main__":
    app()
