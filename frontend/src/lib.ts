import { type ComboboxData, type ComboboxItem, createTheme, type MantineColorsTuple } from "@mantine/core";
import { notifications } from "@mantine/notifications";
import { useMemo } from "react";
import { type AnalysisSettings, type Engine, type Project, type Results, type SieveRef, useSiteSettings } from "./api";
import type { PointSeries } from "./charts";

// Shade 6 of every palette is its filled colour (primaryShade 6); 7 is its hover.
// Graphite: the ink, with a faint graph-paper green at the light end.
const graphite: MantineColorsTuple = [
  "#f2f4f1",
  "#e3e7e3",
  "#cbd2cd",
  "#afb8b2",
  "#8b938f",
  "#5e6663",
  "#2e3236",
  "#25292c",
  "#1c1f22",
  "#141618",
];

// Scale magenta: only for scale objects and scale actions.
const scale: MantineColorsTuple = [
  "#fde8f3",
  "#f9c9e2",
  "#f2a0cb",
  "#ea74b2",
  "#e14a9a",
  "#d82a88",
  "#d0167f",
  "#ae106a",
  "#8c0c55",
  "#6b0941",
];

// Brick: errors and destructive actions.
const brick: MantineColorsTuple = [
  "#fcefee",
  "#f6d4d1",
  "#ecaaa5",
  "#e07f78",
  "#d45a51",
  "#c63e35",
  "#b3261e",
  "#951f18",
  "#771913",
  "#5a130e",
];

export const theme = createTheme({
  fontFamily: "Barlow, system-ui, sans-serif",
  headings: { fontFamily: '"Barlow Condensed", Barlow, system-ui, sans-serif', fontWeight: "600" },
  primaryColor: "graphite",
  primaryShade: 6,
  colors: { graphite, scale, brick },
  black: "#2e3236",
  defaultRadius: "sm",
  radius: { xs: "2px", sm: "4px", md: "6px", lg: "10px", xl: "16px" },
  fontSizes: { xs: "12px", sm: "13px", md: "15px", lg: "18px", xl: "21px" },
  focusRing: "auto",
  cursorType: "pointer",
});

// Fixed per model (colour follows the model, never its rank). Validated with the dataviz
// six-checks script against the white chart surface: slots 1-5 of the reference palette.
export const MODEL_COLORS: Record<string, string> = {
  swebrec: "#257de0",
  rosin_rammler: "#f47230",
  ggs: "#00b894",
  tcm: "#f2a600",
  kuz_ram: "#ee7fac",
};

// Same ramp as the server's overlay (imaging.py): pale for small fragments, deep for large ones.
export const SIZE_RAMP = ["#ffe38c", "#f9bb4f", "#f08a32", "#da5a2a", "#b52f26", "#7d1c1d"];

export const SCALE_INK = "#d0167f";
export const BRICK = "#b3261e";

export type Units = "mm" | "in";

const grouped = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });
const oneDec = new Intl.NumberFormat("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 });

/** Size given in metres, as a number string in the display unit (no unit). */
export function sizeNumber(m: number | null | undefined, units: Units = "mm"): string {
  if (m == null || !Number.isFinite(m)) return "-";
  const v = units === "in" ? m / 0.0254 : m * 1000;
  // inches are coarse: keep a decimal below 100 in (below 10 mm in millimetres)
  return Math.abs(v) < (units === "in" ? 100 : 10) ? oneDec.format(v) : grouped.format(v);
}

export function size(m: number | null | undefined, units: Units = "mm"): string {
  if (m == null || !Number.isFinite(m)) return "-";
  return `${sizeNumber(m, units)} ${units}`;
}

/** Fraction 0 to 1 as a percentage. */
export function pct(f: number | null | undefined, digits?: number): string {
  if (f == null || !Number.isFinite(f)) return "-";
  const v = f * 100;
  const d = digits ?? (Math.abs(v) < 10 && v !== 0 ? 1 : 0);
  return `${v.toFixed(d)}%`;
}

/** Local scale k (px/m) as "1 px = 3.2 mm". */
export function pxSize(k: number | null | undefined, units: Units = "mm"): string {
  if (k == null || !Number.isFinite(k) || k <= 0) return "-";
  const m = 1 / k;
  const v = units === "in" ? m / 0.0254 : m * 1000;
  const txt = v < 1 ? v.toFixed(2) : v < 10 ? v.toFixed(1) : v.toFixed(0);
  return `1 px = ${txt} ${units}`;
}

/** Scene lengths (widths of the view, guide bars) read better in metres, or feet with inches. */
export function sceneUnit(units: Units): { factor: number; unit: "m" | "ft" } {
  return units === "in" ? { factor: 1 / 0.3048, unit: "ft" } : { factor: 1, unit: "m" };
}

export function sceneLength(m: number | null | undefined, units: Units = "mm"): string {
  if (m == null || !Number.isFinite(m)) return "-";
  const { factor, unit } = sceneUnit(units);
  const v = m * factor;
  const txt = v < 10 ? v.toFixed(2) : v < 100 ? v.toFixed(1) : v.toFixed(0);
  return `${txt} ${unit}`;
}

export function date(iso: string | null | undefined): string {
  if (!iso) return "";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "";
  return d.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" });
}

export function dateTime(iso: string | null | undefined): string {
  if (!iso) return "";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "";
  return d.toLocaleString("en-GB", { day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" });
}

/** Local "YYYY-MM-DDTHH:mm" for a datetime-local input. */
export function localInputValue(d = new Date()): string {
  const off = d.getTimezoneOffset() * 60_000;
  return new Date(d.getTime() - off).toISOString().slice(0, 16);
}

export function seconds(s: number | null | undefined): string {
  if (s == null || !Number.isFinite(s)) return "";
  if (s < 60) return `${s < 10 ? s.toFixed(1) : Math.round(s)} s`;
  const m = Math.floor(s / 60);
  return `${m} min ${Math.round(s - 60 * m)} s`;
}

export function plural(n: number, one: string, many = `${one}s`): string {
  return `${n.toLocaleString("en-US")} ${n === 1 ? one : many}`;
}

export const MODEL_NAMES: Record<string, string> = {
  swebrec: "Swebrec",
  rosin_rammler: "Rosin-Rammler",
  ggs: "Gates-Gaudin-Schuhmann",
  tcm: "Two-component (TCM)",
  kuz_ram: "Kuz-Ram",
};

/** Choices for an engine picker: the built-in engines, then trained models (models/custom) in their own group. */
export function engineOptions(engines: readonly Engine[] | undefined): ComboboxData {
  const item = (e: Engine): ComboboxItem => ({ value: e.name, label: e.label, disabled: !e.available });
  const builtin = (engines ?? []).filter((e) => !e.custom).map(item);
  const trained = (engines ?? []).filter((e) => e.custom).map(item);
  return trained.length
    ? [
        { group: "Built-in", items: builtin },
        { group: "Trained models", items: trained },
      ]
    : builtin;
}

/** The note under an engine picker: what the engine does, or why it cannot run. */
export function engineNote(e: Engine | undefined): string | undefined {
  if (!e) return undefined;
  return e.available ? e.description : e.unavailable_reason;
}

export function sieveSeries(refs: SieveRef[] | null | undefined): PointSeries[] {
  return (refs ?? []).map((r) => ({ key: `sieve-${r.id}`, label: r.label, sizes: r.sizes, passing: r.passing }));
}

/** One line describing a record's content, for the imported-data list. */
export function recordSummary(kind: string, payload: Record<string, unknown>, unitsLabel = "mm"): string {
  const n = (v: unknown) => (typeof v === "number" ? Number(v.toPrecision(4)).toString() : String(v));
  if (kind === "payload" && typeof payload.tonnes === "number") return `${n(payload.tonnes)} t`;
  if (kind === "sieve" && Array.isArray(payload.sizes_mm)) {
    const sizes = payload.sizes_mm as number[];
    return `${sizes.length} sieve sizes, ${n(sizes[0])} to ${n(sizes[sizes.length - 1])} ${unitsLabel}`;
  }
  if (kind === "photo") {
    const parts = [
      [payload.make, payload.model].filter(Boolean).join(" "),
      typeof payload.focal_length_mm === "number" ? `${n(payload.focal_length_mm)} mm lens` : "",
      typeof payload.gps_lat === "number" ? "GPS position" : "",
    ].filter(Boolean);
    return parts.join(", ") || "Photo information";
  }
  const keys = Object.keys(payload);
  return keys.length ? keys.slice(0, 4).join(", ") + (keys.length > 4 ? ", ..." : "") : "No values";
}

/** Whether any of the four results comes from the fitted model rather than the measured curve. */
export function anyEstimated(r: Results): boolean {
  return [r.sizes.P50, r.sizes.P80, r.mean, r.fines].some((v) => v?.source === "model");
}

type Json = Record<string, unknown>;

const isObj = (v: unknown): v is Json => !!v && typeof v === "object" && !Array.isArray(v);

/** `over` layered on `base`: objects merge key by key, arrays and scalars replace. */
export function deepMerge<T extends object>(base: T, over: object | null | undefined): T {
  if (!over) return base;
  const out: Json = { ...(base as Json) };
  for (const [k, v] of Object.entries(over)) {
    const b = out[k];
    out[k] = isObj(v) && isObj(b) ? deepMerge(b, v) : v;
  }
  return out as T;
}

/** The parts of `next` that differ from `base`: what an override layer needs to store. */
export function diff(base: object, next: object): Json {
  const out: Json = {};
  const b = base as Json;
  for (const [k, v] of Object.entries(next)) {
    if (isObj(v) && isObj(b[k])) {
      const d = diff(b[k] as Json, v);
      if (Object.keys(d).length) out[k] = d;
    } else if (JSON.stringify(v) !== JSON.stringify(b[k])) {
      out[k] = v;
    }
  }
  return out;
}

/** Site defaults with the project's own settings on top (what a new analysis of this project will use). */
export function useEffectiveSettings(project?: Project | null): AnalysisSettings | undefined {
  const { data } = useSiteSettings();
  const overrides = project?.settings;
  return useMemo(() => {
    if (!data) return undefined;
    return deepMerge(data.effective as unknown as AnalysisSettings, overrides);
  }, [data, overrides]);
}

export function useUnits(project?: Project | null): Units {
  return useEffectiveSettings(project)?.report.units ?? "mm";
}

export function notifyError(err: unknown, title?: string) {
  notifications.show({
    title,
    message: err instanceof Error ? err.message : String(err),
    color: "brick",
    autoClose: 8000,
  });
}

export function notifyDone(message: string, ms = 3500) {
  notifications.show({ message, color: "graphite", autoClose: ms });
}

export const unitFactor = (units: Units) => (units === "in" ? 1 / 0.0254 : 1000);

/** Largest 1-2-5 step at or below v (v > 0). */
export function snapDown125(v: number): number {
  const e = Math.floor(Math.log10(v));
  const m = v / 10 ** e;
  const s = m >= 5 ? 5 : m >= 2 ? 2 : 1;
  return s * 10 ** e;
}

/** Smallest 1-2-5 step at or above v (v > 0). */
export function snapUp125(v: number): number {
  const e = Math.floor(Math.log10(v));
  const m = v / 10 ** e;
  const s = m <= 1 + 1e-9 ? 1 : m <= 2 + 1e-9 ? 2 : m <= 5 + 1e-9 ? 5 : 10;
  return s * 10 ** e;
}

export interface LogTick {
  value: number;
  major: boolean; // decade line
  label: boolean;
}

/** Gridlines of log-cycle paper (1-9 x 10^n) between lo and hi; labels at 1, 2, 5 (decades only when wide). */
export function logTicks(lo: number, hi: number): LogTick[] {
  const out: LogTick[] = [];
  const e0 = Math.floor(Math.log10(lo));
  const e1 = Math.ceil(Math.log10(hi));
  const wide = e1 - e0 > 4;
  for (let e = e0; e <= e1; e++) {
    for (let d = 1; d <= 9; d++) {
      const v = d * 10 ** e;
      if (v < lo * (1 - 1e-9) || v > hi * (1 + 1e-9)) continue;
      out.push({ value: v, major: d === 1, label: d === 1 || (!wide && (d === 2 || d === 5)) });
    }
  }
  return out;
}

const tickFmt = new Intl.NumberFormat("en-US", { maximumFractionDigits: 3 });

export function tickLabel(v: number): string {
  return tickFmt.format(Number(v.toPrecision(3)));
}

/** Display-unit x domain covering the measured range, the read-off sizes and the largest fragment. */
export function sizeDomain(
  sizesU: number[],
  measured: (number | null)[],
  extra: (number | null | undefined)[],
): [number, number] {
  const vals: number[] = [];
  measured.forEach((p, i) => {
    if (p != null && Number.isFinite(p)) vals.push(sizesU[i]);
  });
  for (const v of extra) if (v != null && Number.isFinite(v) && v > 0) vals.push(v);
  if (!vals.length) return [1, 1000];
  const lo = Math.min(...vals) / 1.6;
  const hi = Math.max(...vals) * 1.4;
  return [snapDown125(lo), snapUp125(hi)];
}
