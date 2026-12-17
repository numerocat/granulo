import { SegmentedControl } from "@mantine/core";
import { useElementSize } from "@mantine/hooks";
import { scaleLinear, scaleLog, scalePoint } from "d3-scale";
import { area, line } from "d3-shape";
import { type KeyboardEvent, type PointerEvent, useMemo, useState } from "react";
import {
  date,
  logTicks,
  MODEL_COLORS,
  pct,
  size as fmtSize,
  sizeDomain,
  sizeNumber,
  tickLabel,
  unitFactor,
  type Units,
} from "./lib";

export interface ModelSeries {
  key: string;
  label: string;
  color: string;
  passing: (number | null)[] | null | undefined;
  primary?: boolean;
}

/** Reference points on their own sizes, e.g. a sieving result. */
export interface PointSeries {
  key: string;
  label: string;
  sizes: number[]; // metres
  passing: number[]; // 0 to 1
}

export interface PhotoSeries {
  key: string;
  label: string;
  passing: (number | null)[];
}

export interface ReadOff {
  label: string; // "P50"
  q: number; // 0.5
  value: number | null | undefined; // metres
  estimated: boolean;
}

export interface Threshold {
  label: string;
  size: number; // metres
}

export interface GradingChartProps {
  title: string;
  sizes: number[]; // metres
  measured: (number | null)[];
  xMin: number | null | undefined;
  xMax: number | null | undefined;
  models: ModelSeries[];
  band?: { lower: (number | null)[]; upper: (number | null)[]; level: number } | null;
  photos?: PhotoSeries[];
  points?: PointSeries[];
  readOffs?: ReadOff[];
  thresholds?: Threshold[];
  units: Units;
}

const M = { top: 30, right: 22, bottom: 46, left: 50 };
const Y_TITLE = "Passing (%)";
/** Rough width of 12 px chart text, enough to keep labels apart. */
const textWidth = (s: string) => s.length * 6.4;
/** Right end of the y-axis title, in plot coordinates. */
const Y_TITLE_END = -M.left + 2 + textWidth(Y_TITLE);
const INK = "var(--ink)";

type Visible = Record<string, boolean>;

function finite(v: number | null | undefined): v is number {
  return v != null && Number.isFinite(v);
}

/** Particle-size distribution on log-cycle grading paper: % passing against size. */
export function GradingChart(props: GradingChartProps) {
  const { title, sizes, measured, xMin, xMax, models, band, photos = [], points = [], readOffs = [], units } = props;
  const [view, setView] = useState<"chart" | "table">("chart");
  // only what the user toggled; everything else follows its default, also for series that arrive later
  const [visible, setVisible] = useState<Visible>({});
  const defaults = useMemo(() => {
    const v: Visible = { measured: true, band: true, photos: true, points: true };
    for (const m of models) v[m.key] = !!m.primary;
    return v;
  }, [models]);
  const isOn = (k: string) => visible[k] ?? defaults[k] ?? false;
  const toggle = (k: string) => setVisible((v) => ({ ...v, [k]: !(v[k] ?? defaults[k] ?? false) }));

  const f = unitFactor(units);
  const sizesU = useMemo(() => sizes.map((s) => s * f), [sizes, f]);
  const [lo, hi] = useMemo(
    () =>
      sizeDomain(sizesU, measured, [
        ...readOffs.map((r) => (finite(r.value) ? r.value * f : null)),
        finite(xMax) ? xMax * f : null,
        finite(xMin) ? xMin * f : null,
        ...points.flatMap((p) => p.sizes.map((s) => s * f)),
      ]),
    [sizesU, measured, readOffs, xMax, xMin, f, points],
  );

  const legend = (
    <div className="legend" role="group" aria-label="Series shown" style={{ flex: 1, minWidth: 0 }}>
      <button type="button" aria-pressed={isOn("measured")} onClick={() => toggle("measured")}>
        <LineKey color={INK} width={2} />
        Measured
      </button>
      {models.map((m) =>
        m.passing ? (
          <button key={m.key} type="button" aria-pressed={isOn(m.key)} onClick={() => toggle(m.key)}>
            <LineKey color={m.color} width={2} />
            {m.label}
            {m.primary ? " (primary)" : ""}
          </button>
        ) : null,
      )}
      {band ? (
        <button type="button" aria-pressed={isOn("band")} onClick={() => toggle("band")}>
          <span aria-hidden style={{ width: 16, height: 10, background: "rgba(46,50,54,0.12)", display: "inline-block" }} />
          {Math.round(band.level * 100)}% range over photos
        </button>
      ) : null}
      {photos.length ? (
        <button type="button" aria-pressed={isOn("photos")} onClick={() => toggle("photos")}>
          <LineKey color="var(--ink-3)" width={1} />
          Single photos
        </button>
      ) : null}
      {points.length ? (
        <button type="button" aria-pressed={isOn("points")} onClick={() => toggle("points")}>
          <PointKey />
          {points.length === 1 ? points[0].label : "Sieving"}
        </button>
      ) : null}
    </div>
  );

  return (
    <figure className="chart-figure" aria-label={title}>
      <div className="chart-head">
        {legend}
        <SegmentedControl
          size="xs"
          style={{ flex: "none", alignSelf: "flex-start" }}
          value={view}
          onChange={(v) => setView(v as "chart" | "table")}
          data={[
            { value: "chart", label: "Chart" },
            { value: "table", label: "Table" },
          ]}
          aria-label="Show as"
        />
      </div>
      {view === "chart" ? (
        <Plot {...props} sizesU={sizesU} lo={lo} hi={hi} isOn={isOn} f={f} />
      ) : (
        <CurveTable sizesU={sizesU} lo={lo} hi={hi} measured={measured} models={models.filter((m) => isOn(m.key))}
          band={isOn("band") ? band : null} units={units} />
      )}
    </figure>
  );
}

/** Left edge of a chart's reading box: beside the line at `x`, and always inside the chart. */
const tipAt = (x: number, offset: number, width: number) => Math.max(0, Math.min(x + offset, width - 190));

function LineKey({ color, width }: { color: string; width: number }) {
  return (
    <svg width="22" height="10" aria-hidden style={{ flex: "none" }}>
      <line x1="1" y1="5" x2="21" y2="5" stroke={color} strokeWidth={width} strokeLinecap="round" />
    </svg>
  );
}

const POINT = 8; // marker side, px

function PointKey() {
  return (
    <svg width="22" height="10" aria-hidden style={{ flex: "none" }}>
      <line x1="1" y1="5" x2="21" y2="5" stroke={INK} strokeWidth={1} />
      <rect x={11 - POINT / 2} y={5 - POINT / 2} width={POINT} height={POINT} fill="var(--panel)" stroke={INK}
        strokeWidth={1.5} />
    </svg>
  );
}

interface PlotProps extends GradingChartProps {
  sizesU: number[];
  lo: number;
  hi: number;
  f: number;
  isOn: (k: string) => boolean;
}

function Plot({ title, sizesU, lo, hi, f, measured, xMin, xMax, models, band, photos = [], points = [], readOffs = [], thresholds = [], units, isOn }: PlotProps) {
  const { ref, width } = useElementSize();
  const W = Math.max(width, 320);
  const H = Math.round(Math.min(Math.max(W * 0.52, 300), 520));
  const iw = W - M.left - M.right;
  const ih = H - M.top - M.bottom;
  const x = useMemo(() => scaleLog().domain([lo, hi]).range([0, iw]), [lo, hi, iw]);
  const y = useMemo(() => scaleLinear().domain([0, 1]).range([ih, 0]), [ih]);
  const ticks = useMemo(() => logTicks(lo, hi), [lo, hi]);
  const [hover, setHover] = useState<number | null>(null);

  const inDomain = (i: number) => sizesU[i] >= lo * 0.999 && sizesU[i] <= hi * 1.001;
  const xMinU = finite(xMin) ? xMin * f : null;
  const xMaxU = finite(xMax) ? xMax * f : null;
  const inMeasuredRange = (u: number) => (xMinU == null || u >= xMinU * 0.999) && (xMaxU == null || u <= xMaxU * 1.001);
  const inRange = sizesU.map(inMeasuredRange);
  const dashedKeep = (i: number) =>
    !inRange[i] || (i > 0 && !inRange[i - 1]) || (i < inRange.length - 1 && !inRange[i + 1]);

  const path = (vals: (number | null)[] | null | undefined, keep: (i: number) => boolean = () => true) =>
    vals
      ? line<number>()
          .defined((i) => finite(vals[i]) && inDomain(i) && keep(i))
          .x((i) => x(sizesU[i]))
          .y((i) => y(Math.min(Math.max(vals[i] as number, 0), 1)))(sizesU.map((_, i) => i)) ?? ""
      : "";

  const bandPath =
    band && isOn("band")
      ? area<number>()
          .defined((i) => finite(band.lower[i]) && finite(band.upper[i]) && inDomain(i))
          .x((i) => x(sizesU[i]))
          .y0((i) => y(band.lower[i] as number))
          .y1((i) => y(band.upper[i] as number))(sizesU.map((_, i) => i)) ?? ""
      : "";

  // hover candidates: sizes with at least one visible value
  const candidates = useMemo(() => {
    const out: number[] = [];
    sizesU.forEach((u, i) => {
      if (u < lo || u > hi) return;
      const any =
        (isOn("measured") && finite(measured[i])) || models.some((m) => isOn(m.key) && finite(m.passing?.[i]));
      if (any) out.push(i);
    });
    return out;
  }, [sizesU, lo, hi, measured, models, isOn]);

  const nearest = (px: number) => {
    let best: number | null = null;
    let bd = Infinity;
    for (const i of candidates) {
      const d = Math.abs(x(sizesU[i]) - px);
      if (d < bd) {
        bd = d;
        best = i;
      }
    }
    return best;
  };

  const onMove = (e: PointerEvent<SVGRectElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    setHover(nearest(e.clientX - r.left));
  };

  const onKey = (e: KeyboardEvent<SVGSVGElement>) => {
    if (!candidates.length) return;
    const pos = hover == null ? -1 : candidates.indexOf(hover);
    if (e.key === "ArrowRight") {
      setHover(candidates[Math.min(pos + 1, candidates.length - 1)]);
      e.preventDefault();
    } else if (e.key === "ArrowLeft") {
      setHover(candidates[Math.max(pos <= 0 ? 0 : pos - 1, 0)]);
      e.preventDefault();
    } else if (e.key === "Escape") setHover(null);
  };

  const hx = hover != null ? x(sizesU[hover]) : null;
  const tipLeft = hx != null ? tipAt(M.left + hx, hx > iw * 0.62 ? -180 : 14, W) : 0;

  return (
    <div ref={ref} style={{ position: "relative" }}>
      <svg
        className="plot"
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={`${title}. Use the left and right arrow keys to read values.`}
        tabIndex={0}
        onKeyDown={onKey}
        onBlur={() => setHover(null)}
      >
        <g transform={`translate(${M.left},${M.top})`}>
          {/* log-cycle paper */}
          {ticks.map((t) => (
            <line key={`gx${t.value}`} x1={x(t.value)} x2={x(t.value)} y1={0} y2={ih}
              stroke={t.major ? "var(--grid-major)" : "var(--grid-minor)"} strokeWidth={1} shapeRendering="crispEdges" />
          ))}
          {Array.from({ length: 11 }, (_, k) => k / 10).map((p) => (
            <line key={`gy${p}`} x1={0} x2={iw} y1={y(p)} y2={y(p)}
              stroke={p === 0.5 ? "var(--grid-major)" : "var(--grid-minor)"} strokeWidth={1} shapeRendering="crispEdges" />
          ))}

          {/* below the smallest measurable size the curve is an estimate */}
          {xMinU != null && xMinU > lo ? (
            <g>
              <rect x={0} y={0} width={x(Math.min(xMinU, hi))} height={ih} fill="var(--sunken)" opacity={0.6} />
              <line x1={x(xMinU)} x2={x(xMinU)} y1={0} y2={ih} stroke="var(--ink-3)" strokeWidth={1} />
              <text x={6} y={14} fontSize={12} fill="var(--ink-2)">
                Estimated below {fmtSize(xMinU / f, units)}
              </text>
            </g>
          ) : null}

          {thresholds.map((t) => {
            const u = t.size * f;
            if (u < lo || u > hi) return null;
            const text = `${t.label} ${fmtSize(t.size, units)}`;
            const left = x(u) - 4 - textWidth(text) > Y_TITLE_END + 8;
            return (
              <g key={t.label}>
                <line x1={x(u)} x2={x(u)} y1={0} y2={ih} stroke="var(--ink-3)" strokeWidth={1} />
                <text x={left ? x(u) - 4 : x(u) + 4} y={-8} fontSize={12} fill="var(--ink-2)"
                  textAnchor={left ? "end" : "start"}>
                  {text}
                </text>
              </g>
            );
          })}

          {bandPath ? <path d={bandPath} fill="rgba(46,50,54,0.10)" /> : null}

          {isOn("photos")
            ? photos.map((p) => (
                <path key={p.key} d={path(p.passing)} fill="none" stroke="var(--ink-3)" strokeWidth={1} opacity={0.7} />
              ))
            : null}

          {/* models: solid over the measured range, dashed where extrapolated */}
          {models.map((m) =>
            isOn(m.key) && m.passing ? (
              <g key={m.key}>
                <path d={path(m.passing, (i) => inRange[i])} fill="none" stroke={m.color}
                  strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
                <path d={path(m.passing, dashedKeep)}
                  fill="none" stroke={m.color} strokeWidth={2} strokeDasharray="5 4" strokeLinecap="round" />
              </g>
            ) : null,
          )}

          {isOn("measured") ? (
            <path d={path(measured)} fill="none" stroke={INK} strokeWidth={2.25} strokeLinejoin="round" strokeLinecap="round" />
          ) : null}

          {/* reference points (sieving): hollow squares on a hairline */}
          {isOn("points")
            ? points.map((p) => {
                const idx = p.sizes.map((_, i) => i).filter((i) => p.sizes[i] * f >= lo * 0.999 && p.sizes[i] * f <= hi * 1.001);
                const d = idx.map((i, j) => `${j ? "L" : "M"}${x(p.sizes[i] * f)},${y(p.passing[i])}`).join("");
                return (
                  <g key={p.key}>
                    <path d={d} fill="none" stroke={INK} strokeWidth={1} />
                    {idx.map((i) => (
                      <rect key={i} x={x(p.sizes[i] * f) - POINT / 2} y={y(p.passing[i]) - POINT / 2} width={POINT}
                        height={POINT} fill="var(--panel)" stroke={INK} strokeWidth={1.5}>
                        <title>{`${p.label}: ${pct(p.passing[i])} passing ${fmtSize(p.sizes[i], units)}`}</title>
                      </rect>
                    ))}
                  </g>
                );
              })
            : null}

          {/* read-off construction lines (P50, P80...) */}
          {readOffs.map((r) => {
            if (!finite(r.value)) return null;
            const u = r.value * f;
            if (u < lo || u > hi) return null;
            const px = x(u);
            const py = y(r.q);
            const ink = r.estimated ? "var(--ink-3)" : "var(--ink-2)";
            return (
              <g key={r.label}>
                <path d={`M0,${py} H${px} V${ih}`} fill="none" stroke={ink} strokeWidth={1} strokeDasharray="3 3" />
                <circle cx={px} cy={py} r={4} fill={INK} stroke="var(--panel)" strokeWidth={2} />
                <text x={px + 8} y={py + 16} fontSize={13} fill="var(--ink)" fontWeight={600}
                  paintOrder="stroke" stroke="var(--panel)" strokeWidth={4} strokeLinejoin="round">
                  {r.label} {r.estimated ? "≈ " : ""}
                  {fmtSize(r.value, units)}
                </text>
              </g>
            );
          })}

          {/* axes */}
          <line x1={0} x2={iw} y1={ih} y2={ih} stroke="var(--ink-3)" strokeWidth={1} shapeRendering="crispEdges" />
          <line x1={0} x2={0} y1={0} y2={ih} stroke="var(--ink-3)" strokeWidth={1} shapeRendering="crispEdges" />
          {ticks.filter((t) => t.label).map((t) => (
            <text key={`tx${t.value}`} x={x(t.value)} y={ih + 18} fontSize={12} fill="var(--ink-2)" textAnchor="middle"
              style={{ fontVariantNumeric: "tabular-nums" }}>
              {tickLabel(t.value)}
            </text>
          ))}
          <text x={iw} y={ih + 38} fontSize={12} fill="var(--ink-2)" textAnchor="end">
            Size ({units}), log scale
          </text>
          {[0, 0.2, 0.4, 0.6, 0.8, 1].map((p) => (
            <text key={`ty${p}`} x={-8} y={y(p) + 4} fontSize={12} fill="var(--ink-2)" textAnchor="end"
              style={{ fontVariantNumeric: "tabular-nums" }}>
              {Math.round(p * 100)}
            </text>
          ))}
          <text x={-M.left + 2} y={-14} fontSize={12} fill="var(--ink-2)">
            {Y_TITLE}
          </text>

          {/* crosshair */}
          {hx != null && hover != null ? (
            <g pointerEvents="none">
              <line x1={hx} x2={hx} y1={0} y2={ih} stroke="var(--ink)" strokeWidth={1} opacity={0.5} />
              {isOn("measured") && finite(measured[hover]) ? (
                <circle cx={hx} cy={y(measured[hover] as number)} r={4} fill={INK} stroke="var(--panel)" strokeWidth={2} />
              ) : null}
              {models.map((m) =>
                isOn(m.key) && finite(m.passing?.[hover]) ? (
                  <circle key={m.key} cx={hx} cy={y(m.passing![hover] as number)} r={4} fill={m.color}
                    stroke="var(--panel)" strokeWidth={2} />
                ) : null,
              )}
            </g>
          ) : null}
          <rect className="plot-touch" x={0} y={0} width={iw} height={ih} fill="transparent" onPointerDown={onMove}
            onPointerMove={onMove} onPointerLeave={(e) => e.pointerType !== "touch" && setHover(null)} />
        </g>
      </svg>
      {hover != null ? (
        <div className="chart-tip" style={{ left: tipLeft, top: M.top + 8 }} role="status">
          <div style={{ fontWeight: 600, marginBottom: 4 }}>{fmtSize(sizesU[hover] / f, units)}</div>
          {isOn("measured") && finite(measured[hover]) ? (
            <div className="row">
              <LineKey color={INK} width={2} />
              <span className="v">{pct(measured[hover])}</span>
              <span className="muted">measured</span>
            </div>
          ) : null}
          {models.map((m) =>
            isOn(m.key) && finite(m.passing?.[hover]) ? (
              <div className="row" key={m.key}>
                <LineKey color={m.color} width={2} />
                <span className="v">{pct(m.passing![hover])}</span>
                <span className="muted">{m.label}</span>
              </div>
            ) : null,
          )}
          {band && isOn("band") && finite(band.lower[hover]) && finite(band.upper[hover]) ? (
            <div className="row">
              <span />
              <span className="v">
                {pct(band.lower[hover])} to {pct(band.upper[hover])}
              </span>
              <span className="muted">{Math.round(band.level * 100)}% range</span>
            </div>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}

function CurveTable({ sizesU, lo, hi, measured, models, band, units }: {
  sizesU: number[];
  lo: number;
  hi: number;
  measured: (number | null)[];
  models: ModelSeries[];
  band?: GradingChartProps["band"];
  units: Units;
}) {
  const rows = sizesU
    .map((u, i) => ({ u, i }))
    .filter(({ u, i }) => u >= lo && u <= hi && (finite(measured[i]) || models.some((m) => finite(m.passing?.[i]))));
  return (
    <div style={{ maxHeight: 520, overflow: "auto" }}>
      <table className="data-table">
        <thead>
          <tr>
            <th>Size ({units})</th>
            <th className="r">Measured</th>
            {models.map((m) => (
              <th key={m.key} className="r">{m.label}</th>
            ))}
            {band ? <th className="r">{Math.round(band.level * 100)}% range</th> : null}
          </tr>
        </thead>
        <tbody>
          {rows.map(({ u, i }) => (
            <tr key={i}>
              <td>{tickLabel(u)}</td>
              <td className="r">{pct(measured[i])}</td>
              {models.map((m) => (
                <td key={m.key} className="r">{pct(m.passing?.[i])}</td>
              ))}
              {band ? (
                <td className="r">
                  {finite(band.lower[i]) && finite(band.upper[i]) ? `${pct(band.lower[i])} to ${pct(band.upper[i])}` : "-"}
                </td>
              ) : null}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export interface TrendPoint {
  key: number;
  name: string;
  when: string; // ISO date the project is placed at
  p50: number | null; // metres
  p80: number | null;
  estimated50: boolean;
  estimated80: boolean;
}

// P50 and P80 take the first two slots of the chart palette (validated with the fitted-model colours)
const P50_INK = MODEL_COLORS.swebrec;
const P80_INK = MODEL_COLORS.rosin_rammler;
const TREND_M = { top: 26, right: 44, bottom: 58, left: 56 };

/** P50 and P80 of each project by date. */
export function TrendChart({ points, units }: { points: TrendPoint[]; units: Units }) {
  const { ref, width } = useElementSize();
  const [hover, setHover] = useState<number | null>(null);
  const f = unitFactor(units);

  const W = Math.max(width, 320);
  const H = 340;
  const iw = W - TREND_M.left - TREND_M.right;
  const ih = H - TREND_M.top - TREND_M.bottom;
  const x = useMemo(
    () => scalePoint<number>().domain(points.map((_, i) => i)).range([0, iw]).padding(0.5),
    [points, iw],
  );
  const yMax = useMemo(() => {
    const vals = points.flatMap((p) => [p.p50, p.p80]).filter(finite);
    return Math.max(...vals.map((v) => v * f), 1) * 1.12;
  }, [points, f]);
  const y = useMemo(() => scaleLinear().domain([0, yMax]).range([ih, 0]).nice(), [yMax, ih]);
  const yTicks = y.ticks(5);
  const every = Math.max(1, Math.ceil(points.length / Math.max(1, Math.floor(iw / 90))));

  const path = (get: (p: TrendPoint) => number | null) =>
    line<TrendPoint>()
      .defined((p) => finite(get(p)))
      .x((_, i) => x(i) ?? 0)
      .y((p) => y((get(p) as number) * f))(points) ?? "";

  const nearest = (px: number) => {
    let best: number | null = null;
    let bd = Infinity;
    points.forEach((_, i) => {
      const d = Math.abs((x(i) ?? 0) - px);
      if (d < bd) {
        bd = d;
        best = i;
      }
    });
    return best;
  };
  const onMove = (e: PointerEvent<SVGRectElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    setHover(nearest(e.clientX - r.left));
  };
  const onKey = (e: KeyboardEvent<SVGSVGElement>) => {
    if (!points.length) return;
    if (e.key === "ArrowRight") setHover((h) => Math.min((h ?? -1) + 1, points.length - 1));
    else if (e.key === "ArrowLeft") setHover((h) => Math.max((h ?? 1) - 1, 0));
    else if (e.key === "Escape") setHover(null);
    else return;
    e.preventDefault();
  };

  const last = points.length - 1;
  const lastIdx = (get: (p: TrendPoint) => number | null) => {
    for (let i = last; i >= 0; i--) if (finite(get(points[i]))) return i;
    return -1;
  };
  const hp = hover != null ? points[hover] : null;
  const hx = hover != null ? (x(hover) ?? 0) : 0;

  const series = [
    { key: "p50", label: "P50", ink: P50_INK, get: (p: TrendPoint) => p.p50, est: (p: TrendPoint) => p.estimated50 },
    { key: "p80", label: "P80", ink: P80_INK, get: (p: TrendPoint) => p.p80, est: (p: TrendPoint) => p.estimated80 },
  ];

  return (
    <figure className="chart-figure" aria-label="P50 and P80 by project">
      <div className="legend" role="group" aria-label="Series shown" style={{ marginBottom: 10 }}>
        {series.map((s) => (
          <span key={s.key} className="legend-static">
            <svg width="22" height="10" aria-hidden>
              <line x1="1" y1="5" x2="21" y2="5" stroke={s.ink} strokeWidth="2" />
              <circle cx="11" cy="5" r="4" fill={s.ink} stroke="var(--panel)" strokeWidth="1.5" />
            </svg>
            {s.label}
          </span>
        ))}
        <span className="legend-static small muted">Hollow circles: estimated from the fitted model</span>
      </div>
      <div ref={ref} style={{ position: "relative" }}>
        <svg className="plot" viewBox={`0 0 ${W} ${H}`} role="img" tabIndex={0} onKeyDown={onKey}
          onBlur={() => setHover(null)}
          aria-label="P50 and P80 by project. Use the left and right arrow keys to read each project.">
          <g transform={`translate(${TREND_M.left},${TREND_M.top})`}>
            {yTicks.map((t) => (
              <g key={t}>
                <line x1={0} x2={iw} y1={y(t)} y2={y(t)} stroke={t === 0 ? "var(--ink-3)" : "var(--grid-minor)"}
                  shapeRendering="crispEdges" />
                <text x={-8} y={y(t) + 4} fontSize={12} fill="var(--ink-2)" textAnchor="end"
                  style={{ fontVariantNumeric: "tabular-nums" }}>
                  {t}
                </text>
              </g>
            ))}
            <text x={-TREND_M.left + 2} y={-12} fontSize={12} fill="var(--ink-2)">
              Size ({units})
            </text>
            {points.map((p, i) =>
              i % every === 0 || i === last ? (
                <g key={p.key} transform={`translate(${x(i)},${ih})`}>
                  <text y={18} fontSize={12} fill="var(--ink)" textAnchor="middle">
                    {p.name.length > 14 ? `${p.name.slice(0, 12)}...` : p.name}
                  </text>
                  <text y={34} fontSize={11} fill="var(--ink-2)" textAnchor="middle">
                    {date(p.when)}
                  </text>
                </g>
              ) : null,
            )}

            {series.map((s) => (
              <g key={s.key}>
                <path d={path(s.get)} fill="none" stroke={s.ink} strokeWidth={2} strokeLinejoin="round" />
                {points.map((p, i) =>
                  finite(s.get(p)) ? (
                    <circle key={p.key} cx={x(i)} cy={y((s.get(p) as number) * f)} r={4.5}
                      fill={s.est(p) ? "var(--panel)" : s.ink} stroke={s.est(p) ? s.ink : "var(--panel)"}
                      strokeWidth={s.est(p) ? 2 : 1.5} />
                  ) : null,
                )}
                {lastIdx(s.get) >= 0 ? (
                  <text x={(x(lastIdx(s.get)) ?? 0) + 10} y={y((s.get(points[lastIdx(s.get)]) as number) * f) + 4}
                    fontSize={12} fontWeight={600} fill="var(--ink)">
                    {s.label}
                  </text>
                ) : null}
              </g>
            ))}

            {hp ? <line x1={hx} x2={hx} y1={0} y2={ih} stroke="var(--ink)" opacity={0.4} pointerEvents="none" /> : null}
            <rect className="plot-touch" x={0} y={0} width={iw} height={ih} fill="transparent" onPointerDown={onMove}
              onPointerMove={onMove} onPointerLeave={(e) => e.pointerType !== "touch" && setHover(null)} />
          </g>
        </svg>
        {hp ? (
          <div className="chart-tip" role="status"
            style={{ left: tipAt(TREND_M.left + hx, hx > iw * 0.62 ? -200 : 14, W), top: TREND_M.top + 8 }}>
            <div style={{ fontWeight: 600 }}>{hp.name}</div>
            <div className="small muted" style={{ marginBottom: 4 }}>{date(hp.when)}</div>
            {series.map((s) => (
              <div className="row" key={s.key}>
                <span className="v">
                  {s.est(hp) ? "≈ " : ""}
                  {sizeNumber(s.get(hp), units)} {units}
                </span>
                <span className="muted">{s.label}</span>
              </div>
            ))}
          </div>
        ) : null}
      </div>
    </figure>
  );
}
