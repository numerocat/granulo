import { useMediaQuery } from "@mantine/hooks";
import { useQuery } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import {
  type Analysis,
  type AnalysisSettings,
  type ImageRec,
  type Project,
  type ScaleField,
  type Schemas,
  urls,
  useApplyDefaults,
} from "../api";
import { notifyDone, notifyError, plural, sceneUnit, type Units } from "../lib";
import type { View } from "./Stage";

export type StepKey = "scale" | "area" | "detect" | "review" | "results";

export interface StepProps {
  project: Project;
  image: ImageRec;
  field: ScaleField | undefined;
  settings: AnalysisSettings;
  units: Units;
  view: View | null;
  setView: (v: View | null) => void;
  go: (step: StepKey) => void;
}

/** k(x, y) = a + bx*x + by*y in px/m, in photo pixels; undefined until the scale is set. */
export function kAtFn(field: ScaleField | undefined): ((p: Pt) => number | null) | undefined {
  if (!field?.ok || field.a == null) return undefined;
  const { a, bx, by } = field;
  return (p) => {
    const k = a + (bx ?? 0) * p.x + (by ?? 0) * p.y;
    return k > 0 ? k : null;
  };
}

/** True when the photo's scale is no longer the one a detection was measured with. */
export function scaleChanged(used: Record<string, unknown> | undefined, field: ScaleField | undefined): boolean {
  if (!used || !field?.ok || field.a == null || typeof used.a !== "number") return false;
  const near = (a: number, b: number, tol: number) => Math.abs(a - b) <= tol;
  const tol = 1e-6 * Math.max(Math.abs(field.a), Math.abs(used.a), 1);
  return !(
    near(used.a, field.a, tol) &&
    near(Number(used.bx ?? 0), field.bx ?? 0, 1e-9 + tol / 1000) &&
    near(Number(used.by ?? 0), field.by ?? 0, 1e-9 + tol / 1000)
  );
}

/**
 * How long a detection took, in seconds: the recorded run time, else the engine's own total plus
 * measuring (older runs). Stage timings overlap, so they are never added up. Null when unknown.
 */
export function runSeconds(timings: Record<string, unknown>): number | null {
  const num = (k: string) => (typeof timings[k] === "number" ? (timings[k] as number) : null);
  const run = num("run");
  if (run != null) return run;
  const total = num("total");
  return total != null ? total + (num("measure") ?? 0) : null;
}

/** A point in photo pixels of the original image. */
export interface Pt {
  x: number;
  y: number;
}

export const dist = (a: Pt, b: Pt) => Math.hypot(a.x - b.x, a.y - b.y);

/** True on phones and tablets: the main pointer is a finger, and there may be no keyboard. */
export const useTouch = () => useMediaQuery("(pointer: coarse)", false, { getInitialValueInEffect: false });

/** How close to the first corner (screen px) a click or a tap closes a shape. */
export const closeReach = (evt: MouseEvent) => ((evt as PointerEvent).pointerType === "touch" ? 24 : 10);

/** True when a key press belongs to a text field or button rather than the canvas. */
export function isTyping(e: KeyboardEvent): boolean {
  const t = e.target as HTMLElement | null;
  return !!t && (t.isContentEditable || ["INPUT", "TEXTAREA", "SELECT", "BUTTON"].includes(t.tagName));
}

export function polygonArea(poly: [number, number][]): number {
  let a = 0;
  for (let i = 0; i < poly.length; i++) {
    const [x1, y1] = poly[i];
    const [x2, y2] = poly[(i + 1) % poly.length];
    a += x1 * y2 - x2 * y1;
  }
  return Math.abs(a) / 2;
}

export type Pointer = { pane: string; p: Pt } | null;

/**
 * Where the pointer is, shared by the panes of a side-by-side view so each can mark the spot the other is
 * pointing at. A tiny store: only the marks re-render as the pointer moves.
 */
export interface PointerHub {
  get: () => Pointer;
  set: (p: Pointer) => void;
  subscribe: (fn: () => void) => () => void;
}

export function createPointerHub(): PointerHub {
  let cur: Pointer = null;
  const subs = new Set<() => void>();
  return {
    get: () => cur,
    set: (p) => {
      if (p === cur || (p && cur && p.pane === cur.pane && p.p.x === cur.p.x && p.p.y === cur.p.y)) return;
      cur = p;
      subs.forEach((fn) => fn());
    },
    subscribe: (fn) => {
      subs.add(fn);
      return () => subs.delete(fn);
    },
  };
}

/** Fragment label map at working resolution, decoded from the server's 24-bit PNG. */
export interface LabelMap {
  w: number;
  h: number;
  data: Uint8ClampedArray;
}

export async function loadLabelMap(url: string): Promise<LabelMap> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`Could not load the fragment map (${r.status})`);
  // no colour management: the pixel values are ids, not colours
  const bmp = await createImageBitmap(await r.blob(), { premultiplyAlpha: "none", colorSpaceConversion: "none" });
  const c = document.createElement("canvas");
  c.width = bmp.width;
  c.height = bmp.height;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("This browser cannot read the fragment map.");
  ctx.drawImage(bmp, 0, 0);
  bmp.close();
  return { w: c.width, h: c.height, data: ctx.getImageData(0, 0, c.width, c.height).data };
}

/** Fragment id at a working-resolution pixel: 0 = none, -1 = a gap between fragments. */
export function labelAt(m: LabelMap, x: number, y: number): number {
  const xi = Math.floor(x);
  const yi = Math.floor(y);
  if (xi < 0 || yi < 0 || xi >= m.w || yi >= m.h) return 0;
  const i = (yi * m.w + xi) * 4;
  const id = m.data[i] + 256 * m.data[i + 1] + 65536 * m.data[i + 2];
  return id === 0xffffff ? -1 : id;
}

export const useLabelMap = (analysisId: number | null | undefined) =>
  useQuery({
    queryKey: ["labelmap", analysisId ?? 0],
    queryFn: () => loadLabelMap(urls.labels(analysisId!)),
    enabled: !!analysisId,
    staleTime: Infinity,
    gcTime: 120_000,
  });

export type EditOp = Schemas["EditIn"]["ops"][number];
export type Box = [number, number, number, number]; // x0, y0, x1, y1 (inclusive), label-map pixels
export type Rgba = [number, number, number, number];

const GAP = 0xffffff;

/** The hand edits on top of an analysis, newest first; empty for a detection or a re-measure. */
export function editChain(current: Analysis | null | undefined, all: readonly Analysis[] | undefined): Analysis[] {
  const byId = new Map((all ?? []).map((a) => [a.id, a]));
  const out: Analysis[] = [];
  let a = current ?? undefined;
  while (a && a.kind === "edit" && !out.includes(a)) {
    out.push(a);
    a = a.parent_id != null ? byId.get(a.parent_id) : undefined;
  }
  return out;
}

/** The detection (or re-measure) an analysis builds on: itself unless it is an edit. */
export function baseOf(current: Analysis | null | undefined, all: readonly Analysis[] | undefined): number | null {
  if (!current) return null;
  const chain = editChain(current, all);
  const last = chain.length ? chain[chain.length - 1] : current;
  return last.kind === "edit" ? last.parent_id : last.id;
}

/**
 * The revision to show for a run: the newest finished hand edit made on it, or the run itself. Going back to an
 * earlier run brings its edits back with it.
 */
export function latestRevision(run: Analysis, all: readonly Analysis[] | undefined): Analysis {
  let best = run;
  for (const a of all ?? []) {
    if (a.kind === "edit" && a.status === "done" && a.revision > best.revision && baseOf(a, all) === run.id) best = a;
  }
  return best;
}

/** One line for an edit revision: "Deleted 3 outlines", "Merged 2 fragments", etc. */
export function describeEdit(edit: Record<string, unknown> | null | undefined): string {
  const ops = (Array.isArray(edit?.ops) ? edit.ops : []) as { op?: string; ids?: number[] }[];
  const parts = ops.map((o) => {
    const n = o.ids?.length ?? 0;
    switch (o.op) {
      case "delete":
        return `Deleted ${plural(n, "outline")}`;
      case "merge":
        return `Merged ${n} fragments`;
      case "split":
        return "Split along a line";
      case "add":
        return "Outlined a rock";
      default:
        return "Edited";
    }
  });
  return parts.join("; ") || "Edited";
}

const idAt = (m: LabelMap, x: number, y: number) => {
  const i = (y * m.w + x) * 4;
  return m.data[i] + 256 * m.data[i + 1] + 65536 * m.data[i + 2];
};

/** Bounding box of every fragment, so one fragment can be drawn without scanning the whole map. */
export function fragmentBoxes(m: LabelMap): Map<number, Box> {
  const boxes = new Map<number, Box>();
  for (let y = 0; y < m.h; y++) {
    let prev = -1;
    let box: Box | undefined;
    for (let x = 0; x < m.w; x++) {
      const id = idAt(m, x, y);
      if (id === 0 || id === GAP) continue;
      if (id !== prev || !box) {
        box = boxes.get(id);
        if (!box) {
          box = [x, y, x, y];
          boxes.set(id, box);
        }
        prev = id;
      }
      if (x < box[0]) box[0] = x;
      if (x > box[2]) box[2] = x;
      if (y > box[3]) box[3] = y;
    }
  }
  return boxes;
}

/**
 * RGBA pixels (label-map size) with the given fragments filled and edged, for drawing a selection.
 * A pixel is on the edge when a neighbour up to `edge` pixels away belongs to another fragment.
 */
export function selectionPixels(
  m: LabelMap,
  boxes: Map<number, Box>,
  ids: readonly number[],
  fill: Rgba,
  line: Rgba,
  edge = 2,
): Uint8ClampedArray<ArrayBuffer> {
  const out = new Uint8ClampedArray(m.w * m.h * 4);
  const other = (x: number, y: number, id: number) => x < 0 || y < 0 || x >= m.w || y >= m.h || idAt(m, x, y) !== id;
  for (const id of ids) {
    const b = boxes.get(id);
    if (!b) continue;
    for (let y = b[1]; y <= b[3]; y++) {
      for (let x = b[0]; x <= b[2]; x++) {
        if (idAt(m, x, y) !== id) continue;
        let onEdge = false;
        for (let d = 1; d <= edge && !onEdge; d++) {
          onEdge = other(x - d, y, id) || other(x + d, y, id) || other(x, y - d, id) || other(x, y + d, id);
        }
        const c = onEdge ? line : fill;
        const i = (y * m.w + x) * 4;
        out[i] = c[0];
        out[i + 1] = c[1];
        out[i + 2] = c[2];
        out[i + 3] = c[3];
      }
    }
  }
  return out;
}

/** A canvas showing the selected fragments, or null when nothing is selected. */
export function selectionCanvas(
  m: LabelMap,
  boxes: Map<number, Box>,
  ids: readonly number[],
  fill: Rgba,
  line: Rgba,
): HTMLCanvasElement | null {
  if (!ids.length) return null;
  const c = document.createElement("canvas");
  c.width = m.w;
  c.height = m.h;
  const ctx = c.getContext("2d");
  if (!ctx) return null;
  ctx.putImageData(new ImageData(selectionPixels(m, boxes, ids, fill, line), m.w, m.h), 0, 0);
  return c;
}

const NICE_M = [0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10, 20, 50];
const NICE_FT = [0.25, 0.5, 1, 2, 3, 5, 10, 20, 50, 100, 200];

export const GUIDE_ROWS = [0.12, 0.31, 0.5, 0.69, 0.88];

/** A round length in the display unit close to `targetM` metres, in metres, with its label. */
export function niceLength(targetM: number, units: Units): { m: number; label: string } {
  const { factor, unit } = sceneUnit(units);
  const list = unit === "ft" ? NICE_FT : NICE_M;
  const t = Math.max(targetM * factor, 1e-6);
  const best = list.reduce((a, b) => (Math.abs(Math.log(b / t)) < Math.abs(Math.log(a / t)) ? b : a));
  return { m: best / factor, label: `${best} ${unit}` };
}

/** k(y) = scale (px/m) changing linearly from the top row to the bottom row: a scale from scene widths. */
export function edgeScale(width: number, height: number, topM: number, bottomM: number): (p: Pt) => number | null {
  const kTop = width / topM;
  const kBottom = width / bottomM;
  return (p) => {
    const k = kTop + ((kBottom - kTop) * p.y) / Math.max(height - 1, 1);
    return k > 0 ? k : null;
  };
}

/**
 * Skipping a step: keep what the photo already has, use the default where it has nothing, then go on.
 * The server says what it did (balls found, default scale, areas left out, detection started).
 */
export function useSkip(imageId: number, go: (step: StepKey) => void) {
  const apply = useApplyDefaults(imageId);
  const skip = (body: Partial<Schemas["DefaultsIn"]>, next: StepKey | ((job: boolean) => StepKey)) =>
    apply.mutate(body, {
      onSuccess: (out) => {
        if (out.messages.length) notifyDone(out.messages.join(" "), 9000);
        go(typeof next === "function" ? next(!!out.job) : next);
      },
      onError: (e) => notifyError(e, "Could not use the default"),
    });
  return { skip, busy: apply.isPending };
}

/**
 * An HTMLImageElement for `src`, or null until it has loaded. With `keepPrevious` the last image stays
 * until the next one is ready, so a replaced overlay does not flash.
 */
export function useHtmlImage(src?: string | null, keepPrevious = false): HTMLImageElement | null {
  const [state, setState] = useState<{ src: string; img: HTMLImageElement } | null>(null);
  useEffect(() => {
    if (!src) return;
    let live = true;
    const img = new window.Image();
    img.onload = () => {
      if (live) setState({ src, img });
    };
    img.src = src;
    return () => {
      live = false;
    };
  }, [src]);
  if (!src || !state) return null;
  return state.src === src || keepPrevious ? state.img : null;
}
