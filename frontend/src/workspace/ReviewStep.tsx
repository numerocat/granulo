import { ActionIcon, Button, Group, SegmentedControl, Slider, Switch, Tooltip } from "@mantine/core";
import { IconArrowBackUp, IconArrowForwardUp } from "@tabler/icons-react";
import { useEffect, useEffectEvent, useMemo, useRef, useState } from "react";
import { Circle, Image as KImage, Line } from "react-konva";
import {
  asSettings,
  type Fragment,
  urls,
  useAnalyses,
  useAnalysis,
  useCancelJob,
  useEditAnalysis,
  useFragments,
  useJob,
  useUpdateImage,
} from "../api";
import { Warnings } from "../components";
import { notifyError, plural, seconds, size, SIZE_RAMP, type Units } from "../lib";
import { JobProgress } from "./DetectStep";
import { DrawActions, PhotoStage } from "./Stage";
import {
  closeReach,
  createPointerHub,
  describeEdit,
  dist,
  editChain,
  type EditOp,
  fragmentBoxes,
  isTyping,
  kAtFn,
  labelAt,
  type Pt,
  type Rgba,
  runSeconds,
  selectionCanvas,
  type StepProps,
  useLabelMap,
  useSkip,
  useTouch,
} from "./tools";

type Tool = "select" | "split" | "outline" | "pan";
type Layout = "pair" | "single";
const LAYOUT_KEY = "granulo.review.layout";

const TOOL_HELP: Record<Tool, string> = {
  select:
    "Click a fragment to select it; Shift-click to select more. Delete removes outlines that are not rocks; " +
    "Merge joins the pieces of one rock.",
  split:
    "Click along the gap between two rocks, across the outline from edge to edge. Double-click or press Enter " +
    "to cut.",
  outline:
    "Click around a rock the detection missed, or one with a wrong outline. Close the shape on the first corner " +
    "or press Enter.",
  pan: "Drag to move the photo. Scroll to zoom.",
};

const TOOL_HELP_TOUCH: Record<Tool, string> = {
  select:
    "Tap fragments to select them; tap one again to leave it out. Delete removes outlines that are not rocks; " +
    "Merge joins the pieces of one rock.",
  split: "Tap along the gap between two rocks, across the outline from edge to edge, then cut.",
  outline: "Tap around a rock the detection missed, or one with a wrong outline, then close the shape.",
  pan: "Drag to move the photo. Zoom with two fingers.",
};

const METRIC_NAME: Record<string, string> = {
  minor: "minor axis",
  ecd: "equivalent circle diameter",
  feret_min: "minimum Feret",
  feret_max: "maximum Feret",
  major: "major axis",
};

// Selection in cyan: it stands apart from the yellow-to-red size colours and the dark blue gaps.
const SELECT_FILL: Rgba = [34, 211, 238, 120];
const SELECT_LINE: Rgba = [255, 255, 255, 255];
const DRAW_INK = "#22d3ee";
const NONE: number[] = [];
const round1 = (v: number) => Math.round(v * 10) / 10;

/** " in 1 min 36 s", or nothing when the run time is unknown. */
function tookText(timings: Record<string, unknown>): string {
  const t = runSeconds(timings);
  return t != null ? ` in ${seconds(t)}` : "";
}

function fragmentSize(f: Fragment, metric: string): number {
  switch (metric) {
    case "ecd":
      return f.ecd_m;
    case "feret_min":
      return f.feret_min_m;
    case "feret_max":
      return f.feret_max_m;
    case "major":
      return f.major_m;
    default:
      return f.minor_m;
  }
}

function areaText(m2: number): string {
  return m2 < 0.01 ? `${(m2 * 1e4).toFixed(0)} cm²` : `${m2.toFixed(2)} m²`;
}

function SizeLegend({ range, units, metric }: { range: [number, number]; units: Units; metric: string }) {
  const [lo, hi] = range;
  return (
    <section>
      <h3 className="h3">Colour shows fragment size</h3>
      <div className="ramp" style={{ background: `linear-gradient(to right, ${SIZE_RAMP.join(", ")})` }} aria-hidden />
      <div className="ramp-labels small">
        <span>{size(10 ** lo, units)}</span>
        <span>{size(10 ** ((lo + hi) / 2), units)}</span>
        <span>{size(10 ** hi, units)}</span>
      </div>
      <p className="small muted" style={{ marginTop: 6 }}>
        Size is the {METRIC_NAME[metric] ?? metric}. Blue marks gaps between fragments; the darkened part is outside the
        analysis area.
      </p>
    </section>
  );
}

export function ReviewStep({ image, field, units, view, setView, go }: StepProps) {
  const { data: a } = useAnalysis(image.current_analysis_id);
  const done = a?.status === "done" ? a : null;
  const { data: frags } = useFragments(done?.id);
  const { data: labels } = useLabelMap(done?.id);
  const { data: analyses } = useAnalyses(image.id);
  const edit = useEditAnalysis(image.id);
  const setCurrent = useUpdateImage(image.id);
  const [show, setShow] = useState(true);
  const [opacity, setOpacity] = useState(100);
  const [hover, setHover] = useState<Fragment | null>(null);
  const [tool, setTool] = useState<Tool>("select");
  const [sel, setSel] = useState<{ aid: number; ids: number[] }>({ aid: 0, ids: NONE });
  const [pts, setPtsState] = useState<Pt[]>([]);
  const ptsRef = useRef<Pt[]>([]);
  const [cursor, setCursor] = useState<Pt | null>(null);
  const [redo, setRedo] = useState<number[]>([]);
  const lastScale = useRef(1);
  const touch = useTouch();
  const [layout, setLayoutState] = useState<Layout>(() => {
    const saved = localStorage.getItem(LAYOUT_KEY);
    // two views need a wide screen; on a phone one large view is easier
    return saved === "single" || saved === "pair" ? saved : window.innerWidth <= 900 ? "single" : "pair";
  });
  const setLayout = (l: Layout) => {
    localStorage.setItem(LAYOUT_KEY, l);
    setLayoutState(l);
  };
  const hub = useMemo(() => createPointerHub(), []);
  const active = analyses?.find((x) => x.status === "queued" || x.status === "running");
  const { data: job } = useJob(active?.job);
  const cancel = useCancelJob();
  const { skip, busy: skipping } = useSkip(image.id, go);

  const byId = useMemo(() => new Map((frags?.items ?? []).map((f) => [f.id, f])), [frags]);
  const ws = Number(done?.meta.working_scale ?? frags?.working_scale ?? 1);
  const metric = asSettings(done?.settings)?.psd.size_metric ?? "minor";
  const range = done?.meta.overlay_log10_range as [number, number] | null | undefined;
  const boxes = useMemo(() => (labels ? fragmentBoxes(labels) : null), [labels]);
  // a selection belongs to one revision: after an edit or an undo it is empty again
  const selected = done && sel.aid === done.id ? sel.ids : NONE;
  const highlight = useMemo(
    () => (labels && boxes && selected.length ? selectionCanvas(labels, boxes, selected, SELECT_FILL, SELECT_LINE) : null),
    [labels, boxes, selected],
  );
  const chain = useMemo(() => editChain(done, analyses), [done, analyses]);
  const busy = edit.isPending || setCurrent.isPending;
  const W = image.width;
  const H = image.height;
  const clamp = (p: Pt): Pt => ({ x: Math.min(Math.max(p.x, 0), W), y: Math.min(Math.max(p.y, 0), H) });

  const setPts = (next: Pt[]) => {
    ptsRef.current = next;
    setPtsState(next);
  };
  const select = (ids: number[]) => setSel({ aid: done?.id ?? 0, ids });
  const chooseTool = (t: Tool) => {
    setTool(t);
    setPts([]);
  };

  const apply = (ops: EditOp[]) => {
    if (!done || busy) return;
    edit.mutate(
      { analysisId: done.id, ops },
      {
        onSuccess: () => setRedo([]),
        onError: (e) => notifyError(e, "Could not change the outlines"),
        onSettled: () => setPts([]),
      },
    );
  };
  const removeSelected = () => {
    if (selected.length) apply([{ op: "delete", ids: selected }]);
  };
  const mergeSelected = () => {
    if (selected.length >= 2) apply([{ op: "merge", ids: selected }]);
  };
  const finishDrawing = (points: Pt[], scale: number) => {
    // a double-click adds the last point twice
    const clean = points.filter((q, i) => i === 0 || dist(q, points[i - 1]) * scale > 3);
    const line = clean.map((q): [number, number] => [round1(q.x), round1(q.y)]);
    if (tool === "split" && line.length >= 2) apply([{ op: "split", line }]);
    else if (tool === "outline" && line.length >= 3) apply([{ op: "add", polygon: line }]);
    else setPts([]);
  };

  // Undo makes the parent revision current again; redo walks back down while nothing new was edited.
  const canUndo = !!done && done.kind === "edit" && done.parent_id != null;
  const redoTarget = redo.length ? analyses?.find((x) => x.id === redo[redo.length - 1]) : undefined;
  const canRedo = !!done && !!redoTarget && redoTarget.parent_id === done.id;
  const undo = () => {
    if (!canUndo || busy || done?.parent_id == null) return;
    const from = done.id;
    setCurrent.mutate(
      { current_analysis_id: done.parent_id },
      { onSuccess: () => setRedo((r) => [...r, from]), onError: (e) => notifyError(e, "Could not undo") },
    );
  };
  const redoEdit = () => {
    if (!canRedo || busy || !redoTarget) return;
    setCurrent.mutate(
      { current_analysis_id: redoTarget.id },
      { onSuccess: () => setRedo((r) => r.slice(0, -1)), onError: (e) => notifyError(e, "Could not redo") },
    );
  };

  const onKey = useEffectEvent((e: KeyboardEvent) => {
    if (isTyping(e)) return;
    const k = e.key.toLowerCase();
    if (e.ctrlKey || e.metaKey) {
      if (k === "z") {
        e.preventDefault();
        if (e.shiftKey) redoEdit();
        else undo();
      } else if (k === "y") {
        e.preventDefault();
        redoEdit();
      }
      return;
    }
    const cur = ptsRef.current;
    if (e.key === "Escape") {
      if (cur.length) setPts([]);
      else select(NONE);
    } else if (e.key === "Enter" && cur.length) {
      finishDrawing(cur, lastScale.current);
    } else if (e.key === "Backspace" && cur.length) {
      e.preventDefault();
      setPts(cur.slice(0, -1));
    } else if ((e.key === "Delete" || e.key === "Backspace") && tool === "select" && selected.length) {
      e.preventDefault();
      removeSelected();
    } else if (k === "m" && tool === "select") mergeSelected();
    else if (k === "o") setShow((s) => !s);
    else if (k === "v") chooseTool("select");
    else if (k === "s") chooseTool("split");
    else if (k === "a") chooseTool("outline");
  });
  useEffect(() => {
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const drawing = tool === "split" || tool === "outline";
  const selectedSizes = selected.length <= 3 ? selected.map((id) => byId.get(id)).filter((f) => !!f) : [];

  const pair = layout === "pair";
  const onDown = (pt: Pt, scale: number, evt: MouseEvent) => {
          lastScale.current = scale;
          if (!done || busy) return;
          if (tool === "select") {
            if (!labels) return;
            const id = labelAt(labels, pt.x * ws, pt.y * ws);
            const finger = (evt as PointerEvent).pointerType === "touch"; // no Shift key: taps add up
            const more = finger ? id > 0 : evt.shiftKey || evt.ctrlKey || evt.metaKey;
            if (id <= 0) {
              if (!more) select(NONE);
            } else if (more) {
              select(selected.includes(id) ? selected.filter((x) => x !== id) : [...selected, id]);
            } else {
              select(selected.length === 1 && selected[0] === id ? NONE : [id]);
            }
          } else if (drawing) {
            const q = clamp(pt);
            const cur = ptsRef.current;
            if (tool === "outline" && cur.length >= 3 && dist(q, cur[0]) * scale < closeReach(evt)) finishDrawing(cur, scale);
            else setPts([...cur, q]);
          }
  };
  const onDblClick = (_pt: Pt, scale: number) => {
          // Konva calls any two quick clicks a double-click; a real one puts both on the same spot
          const cur = ptsRef.current;
          const n = cur.length;
          const enough = (tool === "split" && n >= 3) || (tool === "outline" && n >= 4);
          if (enough && dist(cur[n - 1], cur[n - 2]) * scale < 6) finishDrawing(cur, scale);
  };
  const onMove = (pt: Pt | null, scale: number) => {
          lastScale.current = scale;
          if (drawing && ptsRef.current.length) setCursor(pt ? clamp(pt) : null);
          if (!pt || !labels) {
            setHover(null);
            return;
          }
          const id = labelAt(labels, pt.x * ws, pt.y * ws);
          setHover(id > 0 ? (byId.get(id) ?? null) : null);
  };
  const shapes = (scale: number) => (
          <>
            {highlight ? <KImage image={highlight} width={W} height={H} listening={false} /> : null}
            {pts.length ? (
              <Line points={[...pts.flatMap((q) => [q.x, q.y]), ...(cursor ? [cursor.x, cursor.y] : [])]}
                stroke={DRAW_INK} strokeWidth={2} dash={tool === "outline" ? [6, 4] : undefined}
                strokeScaleEnabled={false} listening={false} />
            ) : null}
            {pts.map((q, i) => (
              <Circle key={i} x={q.x} y={q.y} radius={(i === 0 ? 5 : 3.5) / scale} fill={i === 0 ? DRAW_INK : "#000000"}
                stroke={i === 0 ? "#000000" : DRAW_INK} strokeWidth={1.5} strokeScaleEnabled={false} listening={false} />
            ))}
          </>
  );
  const stage = (pane: "photo" | "outlines") => (
      <PhotoStage key={pane} width={W} height={H} photo={urls.preview(image.id)}
        overlay={pane === "outlines" && done && show ? urls.overlay(done.id) : null}
        overlayOpacity={pair ? 1 : opacity / 100} view={view} onView={setView}
        link={pair ? { hub, pane } : undefined} caption={pair ? (pane === "photo" ? "Photo" : "Outlines") : undefined}
        tools={!pair || pane === "outlines"}
        pan={tool === "pan"} taps units={units} kAt={kAtFn(field)}
        cursor={drawing ? "crosshair" : hover ? "pointer" : "default"}
        onDown={onDown} onDblClick={onDblClick} onMove={onMove}
        status={
          busy ? (
            <span>Saving the change...</span>
          ) : hover ? (
            <span>Fragment {size(fragmentSize(hover, metric), units)}</span>
          ) : null
        }>
        {shapes}
      </PhotoStage>
  );

  return (
    <div className="ws-body">
      {pair ? (
        <div className="stage-pair">
          {stage("photo")}
          {stage("outlines")}
        </div>
      ) : (
        stage("outlines")
      )}

      <aside className="side">
        <div>
          <h2 className="h2">Review</h2>
          {done ? (
            <p className="muted">
              {chain.length
                ? `${plural(done.n_fragments, "fragment")} after ${plural(chain.length, "hand edit")}.`
                : `${plural(done.n_fragments, "fragment")} found${tookText(done.timings)}.`}{" "}
              Check that the outlines follow the rocks and fix the ones that don't. If most are wrong, try another
              engine or adjust the area.
            </p>
          ) : (
            <p className="muted">
              {active ? "Detecting the fragments; the outlines appear here when it is done." : "No fragments have been detected in this photo yet."}
            </p>
          )}
        </div>

        {active && job ? (
          <JobProgress job={job} cancelling={cancel.isPending}
            onCancel={() => cancel.mutate(job.id, { onError: (e) => notifyError(e, "Could not cancel") })} />
        ) : null}

        {done ? (
          <>
            <div className="stack">
              <SegmentedControl fullWidth value={layout} onChange={(v) => setLayout(v as Layout)}
                data={[
                  { value: "pair", label: "Photo and outlines" },
                  { value: "single", label: "One view" },
                ]} />
              {pair ? (
                <p className="small muted">
                  Both views move and zoom together{touch ? "" : "; the cross marks where you point in the other one"}.
                  Edit in either.
                </p>
              ) : null}
              <Switch label={touch ? "Show outlines" : "Show outlines (O)"} checked={show} onChange={(e) => setShow(e.currentTarget.checked)} />
              {!pair ? (
                <div>
                  <div className="field-label">Outline opacity</div>
                  <Slider value={opacity} onChange={setOpacity} min={20} max={100} step={5} disabled={!show}
                    label={(v) => `${v}%`} aria-label="Outline opacity" color="graphite" />
                </div>
              ) : null}
            </div>

            {range ? <SizeLegend range={range} units={units} metric={metric} /> : null}

            <section className="stack side-first">
              <div className="row-between">
                <h3 className="h3" style={{ margin: 0 }}>
                  Fix the outlines
                </h3>
                <Group gap={4}>
                  <Tooltip label="Undo (Ctrl+Z)">
                    <ActionIcon variant="default" aria-label="Undo" disabled={!canUndo || busy} onClick={undo}>
                      <IconArrowBackUp size={16} />
                    </ActionIcon>
                  </Tooltip>
                  <Tooltip label="Redo (Ctrl+Shift+Z)">
                    <ActionIcon variant="default" aria-label="Redo" disabled={!canRedo || busy} onClick={redoEdit}>
                      <IconArrowForwardUp size={16} />
                    </ActionIcon>
                  </Tooltip>
                </Group>
              </div>
              <SegmentedControl fullWidth value={tool} onChange={(v) => chooseTool(v as Tool)} disabled={busy}
                data={[
                  { value: "select", label: "Select" },
                  { value: "split", label: "Split" },
                  { value: "outline", label: "Outline" },
                  { value: "pan", label: "Move" },
                ]} />
              <p className="small muted" style={{ margin: 0 }}>
                {(touch ? TOOL_HELP_TOUCH : TOOL_HELP)[tool]}
              </p>
              {drawing && pts.length ? (
                <DrawActions label={tool === "split" ? "Cut" : "Close the shape"}
                  ready={!busy && pts.length >= (tool === "split" ? 2 : 3)}
                  onFinish={() => finishDrawing(pts, lastScale.current)} onBack={() => setPts(pts.slice(0, -1))}
                  onClear={() => setPts([])} />
              ) : null}
              {tool === "select" && selected.length ? (
                <div className="stack" aria-live="polite">
                  <div className="small">
                    {plural(selected.length, "fragment")} selected
                    {selectedSizes.length
                      ? `: ${selectedSizes.map((f) => size(fragmentSize(f, metric), units)).join(", ")}`
                      : ""}
                  </div>
                  <Group gap={8} grow>
                    <Button variant="default" onClick={removeSelected} loading={edit.isPending} disabled={busy}>
                      {touch ? "Delete" : "Delete (Del)"}
                    </Button>
                    <Button variant="default" onClick={mergeSelected} disabled={busy || selected.length < 2}>
                      {touch ? "Merge" : "Merge (M)"}
                    </Button>
                  </Group>
                </div>
              ) : null}
              {chain.length ? (
                <div>
                  <div className="small muted">Last changes</div>
                  <ul className="small" style={{ margin: "4px 0 0", paddingLeft: 18 }}>
                    {chain.slice(0, 3).map((x) => (
                      <li key={x.id}>{describeEdit(x.edit)}</li>
                    ))}
                  </ul>
                </div>
              ) : null}
            </section>

            <section aria-live="polite">
              <h3 className="h3">{touch ? "Fragment tapped" : "Under the cursor"}</h3>
              {hover ? (
                <dl className="kv">
                  <dt>Size</dt>
                  <dd>{size(fragmentSize(hover, metric), units)}</dd>
                  <dt>Area</dt>
                  <dd>{areaText(hover.area_m2)}</dd>
                  <dt>Elongation</dt>
                  <dd>{(hover.major_m / Math.max(hover.minor_m, 1e-9)).toFixed(1)}</dd>
                  <dt>In the curve</dt>
                  <dd>{hover.touches_edge ? "No, cut by the area edge" : "Yes"}</dd>
                </dl>
              ) : (
                <p className="small muted">{touch ? "Tap" : "Point at"} a fragment to read its size.</p>
              )}
            </section>

            <Warnings items={done.warnings} />
            <div className="side-foot">
              <Button fullWidth onClick={() => go("results")}>
                Next: results
              </Button>
            </div>
          </>
        ) : active ? null : (
          <div className="side-foot stack">
            <Button onClick={() => go("detect")}>Go to detection</Button>
            <Button variant="subtle" color="graphite" loading={skipping}
              onClick={() => skip({ scale: true, area: true, detect: true }, "review")}>
              Detect with the defaults
            </Button>
          </div>
        )}
      </aside>
    </div>
  );
}
