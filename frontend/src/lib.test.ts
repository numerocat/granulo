import { describe, expect, it } from "vitest";
import type { Analysis, Engine, ScaleField } from "./api";
import {
  deepMerge,
  diff,
  engineNote,
  engineOptions,
  logTicks,
  pct,
  pxSize,
  recordSummary,
  sieveSeries,
  size,
  sizeDomain,
  sizeNumber,
  snapDown125,
  snapUp125,
  tickLabel,
  unitFactor,
} from "./lib";
import {
  baseOf,
  describeEdit,
  editChain,
  fragmentBoxes,
  labelAt,
  type LabelMap,
  latestRevision,
  polygonArea,
  type Rgba,
  scaleChanged,
  selectionPixels,
} from "./workspace/tools";

describe("format", () => {
  it("shows sizes in mm or inches", () => {
    expect(size(0.2345)).toBe("235 mm");
    expect(size(0.0042)).toBe("4.2 mm");
    expect(size(0.254, "in")).toBe("10.0 in");
    expect(sizeNumber(1.5)).toBe("1,500");
    expect(size(null)).toBe("-");
  });

  it("shows fractions as percentages", () => {
    expect(pct(0.5)).toBe("50%");
    expect(pct(0.042)).toBe("4.2%");
    expect(pct(0)).toBe("0%");
    expect(pct(undefined)).toBe("-");
  });

  it("states the pixel size from the local scale", () => {
    expect(pxSize(400)).toBe("1 px = 2.5 mm");
    expect(pxSize(50)).toBe("1 px = 20 mm");
    expect(pxSize(0)).toBe("-");
  });
});

describe("scale of a finished detection", () => {
  const field = { ok: true, n_refs: 2, a: 110, bx: 0, by: 0.45 } as ScaleField;

  it("is the photo's scale until a reference changes", () => {
    expect(scaleChanged({ a: 110, bx: 0, by: 0.45 }, field)).toBe(false);
    expect(scaleChanged({ a: 110 * (1 + 1e-12), bx: 0, by: 0.45 }, field)).toBe(false);
    expect(scaleChanged({ a: 55, bx: 0, by: 0.225 }, field)).toBe(true);
    expect(scaleChanged({ a: 110, bx: 0, by: 0.46 }, field)).toBe(true);
  });

  it("is not called changed when either scale is unknown", () => {
    expect(scaleChanged({}, field)).toBe(false);
    expect(scaleChanged(undefined, field)).toBe(false);
    expect(scaleChanged({ a: 55 }, undefined)).toBe(false);
  });
});

describe("settings layers", () => {
  const base = { fit: { models: ["swebrec", "rosin_rammler"], primary_model: "swebrec" }, report: { units: "mm", fines_m: 0.01 } };

  it("merges objects key by key and replaces arrays", () => {
    const m = deepMerge(base, { fit: { models: ["ggs"] } });
    expect(m.fit).toEqual({ models: ["ggs"], primary_model: "swebrec" });
    expect(m.report).toBe(base.report);
  });

  it("stores only what differs, and the diff restores the edit", () => {
    const next = deepMerge(base, { report: { fines_m: 0.02 } });
    const d = diff(base, next);
    expect(d).toEqual({ report: { fines_m: 0.02 } });
    expect(deepMerge(base, d)).toEqual(next);
    expect(diff(base, base)).toEqual({});
  });
});

describe("label map", () => {
  it("decodes ids as R + 256 G + 65536 B, with white as a gap", () => {
    const data = new Uint8ClampedArray([
      0, 0, 0, 255, // background
      44, 1, 0, 255, // 300
      255, 255, 255, 255, // gap
      1, 0, 1, 255, // 65537
    ]);
    const m: LabelMap = { w: 2, h: 2, data };
    expect(labelAt(m, 0, 0)).toBe(0);
    expect(labelAt(m, 1.7, 0.2)).toBe(300);
    expect(labelAt(m, 0, 1)).toBe(-1);
    expect(labelAt(m, 1, 1)).toBe(65537);
    expect(labelAt(m, 5, 5)).toBe(0);
  });
});

describe("polygon area", () => {
  it("is the shoelace area whatever the winding", () => {
    expect(polygonArea([[0, 0], [10, 0], [10, 5], [0, 5]])).toBe(50);
    expect(polygonArea([[0, 0], [0, 5], [10, 5], [10, 0]])).toBe(50);
  });
});

const eng = (name: string, custom = false, available = true) =>
  ({ name, label: name.toUpperCase(), description: `about ${name}`, available, unavailable_reason: "no weights", custom }) as Engine;

describe("engine picker", () => {
  it("lists built-in engines flat when there are no trained models", () => {
    expect(engineOptions([eng("hybrid"), eng("cellpose", false, false)])).toEqual([
      { value: "hybrid", label: "HYBRID", disabled: false },
      { value: "cellpose", label: "CELLPOSE", disabled: true },
    ]);
  });

  it("puts trained models in their own group", () => {
    const data = engineOptions([eng("hybrid"), eng("custom:bucket", true)]);
    expect(data).toEqual([
      { group: "Built-in", items: [{ value: "hybrid", label: "HYBRID", disabled: false }] },
      { group: "Trained models", items: [{ value: "custom:bucket", label: "CUSTOM:BUCKET", disabled: false }] },
    ]);
  });

  it("explains an engine that cannot run", () => {
    expect(engineNote(eng("hybrid"))).toBe("about hybrid");
    expect(engineNote(eng("custom:x", true, false))).toBe("no weights");
    expect(engineNote(undefined)).toBeUndefined();
  });
});

describe("imported records", () => {
  it("are summed up in one line", () => {
    expect(recordSummary("payload", { tonnes: 231.5 })).toBe("231.5 t");
    expect(recordSummary("sieve", { sizes_mm: [25, 100, 1000] })).toBe("3 sieve sizes, 25 to 1000 mm");
    expect(recordSummary("photo", {})).toBe("Photo information");
    expect(recordSummary("drone", { a: 1, b: 2, c: 3, d: 4, e: 5 })).toBe("a, b, c, d, ...");
  });

  it("sieving results become points on the chart", () => {
    const refs = [{ id: 3, label: "Sieving", source: "csv", recorded_at: null, sizes: [0.1], passing: [0.5], p50: 0.1, p80: null }];
    expect(sieveSeries(refs)).toEqual([{ key: "sieve-3", label: "Sieving", sizes: [0.1], passing: [0.5] }]);
    expect(sieveSeries(null)).toEqual([]);
  });
});

describe("1-2-5 snapping", () => {
  it("snaps down and up to the 1-2-5 series", () => {
    expect(snapDown125(37)).toBe(20);
    expect(snapDown125(0.06)).toBeCloseTo(0.05);
    expect(snapUp125(37)).toBe(50);
    expect(snapUp125(51)).toBe(100);
    expect(snapUp125(200)).toBe(200);
  });
});

describe("log-cycle grid", () => {
  it("draws every 1-9 line with decades as major lines", () => {
    const t = logTicks(10, 1000);
    expect(t.map((x) => x.value)).toHaveLength(19);
    expect(t.filter((x) => x.major).map((x) => x.value)).toEqual([10, 100, 1000]);
    expect(t.filter((x) => x.label).map((x) => x.value)).toEqual([10, 20, 50, 100, 200, 500, 1000]);
  });

  it("labels only decades on a wide range", () => {
    const labels = logTicks(0.01, 1000).filter((x) => x.label).map((x) => x.value);
    expect(labels).toEqual([0.01, 0.1, 1, 10, 100, 1000]);
  });

  it("formats tick labels without float noise", () => {
    expect(tickLabel(0.30000000000000004)).toBe("0.3");
    expect(tickLabel(2000)).toBe("2,000");
  });
});

describe("size domain", () => {
  it("covers the measured points and read-offs, snapped outward", () => {
    const sizes = [10, 20, 40, 80, 160, 320];
    const measured = [null, 0.1, 0.3, 0.6, 0.9, null];
    const [lo, hi] = sizeDomain(sizes, measured, [600]);
    expect(lo).toBeLessThanOrEqual(20 / 1.6);
    expect(hi).toBeGreaterThanOrEqual(600 * 1.4);
    expect([1, 2, 5]).toContain(Number((lo / 10 ** Math.floor(Math.log10(lo))).toFixed(6)));
  });

  it("falls back when nothing is measured", () => {
    expect(sizeDomain([1, 2], [null, null], [])).toEqual([1, 1000]);
  });

  it("converts metres to display units", () => {
    expect(unitFactor("mm")).toBe(1000);
    expect(1 * unitFactor("in")).toBeCloseTo(39.37, 2);
  });
});

const GAP = 0xffffff;

/** A label map from rows of ids, encoded like the server's PNG (id = R + 256 G + 65536 B). */
function labelMap(rows: number[][]): LabelMap {
  const h = rows.length;
  const w = rows[0].length;
  const data = new Uint8ClampedArray(w * h * 4);
  rows.flat().forEach((id, i) => {
    data[i * 4] = id & 0xff;
    data[i * 4 + 1] = (id >> 8) & 0xff;
    data[i * 4 + 2] = (id >> 16) & 0xff;
    data[i * 4 + 3] = 255;
  });
  return { w, h, data };
}

const rev = (id: number, kind: string, parent_id: number | null, edit: Record<string, unknown> = {}) =>
  ({ id, revision: id, status: "done", kind, parent_id, edit }) as unknown as Analysis;

describe("edit history", () => {
  const all = [
    rev(1, "segment", null),
    rev(2, "edit", 1, { ops: [{ op: "delete", ids: [4, 9, 12] }] }),
    rev(3, "edit", 2, { ops: [{ op: "merge", ids: [5, 6] }] }),
    rev(4, "measure", 1),
  ];

  it("follows the edits down to the run they started from", () => {
    expect(editChain(all[2], all).map((a) => a.id)).toEqual([3, 2]);
    expect(baseOf(all[2], all)).toBe(1);
    expect(editChain(all[0], all)).toEqual([]);
    expect(baseOf(all[3], all)).toBe(4);
    expect(baseOf(undefined, all)).toBeNull();
  });

  it("brings a run back with its newest edit", () => {
    const withOther = [...all, rev(5, "segment", null), rev(6, "edit", 5), rev(7, "edit", 2)];
    expect(latestRevision(withOther[0], withOther).id).toBe(7); // newest edit on run 1, even on a side branch
    expect(latestRevision(withOther[4], withOther).id).toBe(6);
    expect(latestRevision(withOther[3], withOther).id).toBe(4); // a re-measure with no edits on it
  });

  it("names each change", () => {
    expect(describeEdit(all[1].edit)).toBe("Deleted 3 outlines");
    expect(describeEdit(all[2].edit)).toBe("Merged 2 fragments");
    expect(describeEdit({ ops: [{ op: "split", line: [] }, { op: "add", polygon: [] }] })).toBe(
      "Split along a line; Outlined a rock",
    );
    expect(describeEdit({})).toBe("Edited");
  });
});

describe("selection drawing", () => {
  const m = labelMap([
    [0, 7, 7, 7, 0, 0],
    [0, 7, 7, 7, GAP, 3],
    [0, 7, 7, 7, GAP, 3],
    [0, 0, 0, 0, 0, 3],
  ]);
  const fill: Rgba = [1, 2, 3, 100];
  const line: Rgba = [255, 255, 255, 255];
  const at = (px: Uint8ClampedArray, x: number, y: number) => Array.from(px.slice((y * m.w + x) * 4, (y * m.w + x) * 4 + 4));

  it("finds each fragment's bounding box and skips gaps and fines", () => {
    const boxes = fragmentBoxes(m);
    expect([...boxes.keys()].sort()).toEqual([3, 7]);
    expect(boxes.get(7)).toEqual([1, 0, 3, 2]);
    expect(boxes.get(3)).toEqual([5, 1, 5, 3]);
  });

  it("fills the inside and edges the border of the selected fragments only", () => {
    const px = selectionPixels(m, fragmentBoxes(m), [7], fill, line, 1);
    expect(at(px, 2, 1)).toEqual(fill); // inside
    expect(at(px, 1, 1)).toEqual(line); // next to fines
    expect(at(px, 2, 0)).toEqual(line); // photo border
    expect(at(px, 5, 2)).toEqual([0, 0, 0, 0]); // not selected
    expect(at(px, 0, 0)).toEqual([0, 0, 0, 0]); // fines
  });
});
