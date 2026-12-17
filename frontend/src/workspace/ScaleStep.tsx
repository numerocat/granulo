import { ActionIcon, Button, NumberInput, SegmentedControl, Switch } from "@mantine/core";
import { IconFocus2, IconTrash } from "@tabler/icons-react";
import { type FormEvent, useEffect, useEffectEvent, useRef, useState } from "react";
import { Circle, Ellipse, Group, Label, Line, Tag, Text } from "react-konva";
import {
  type ScaleField,
  type ScaleRef,
  urls,
  useAddRef,
  useAnalysis,
  useBallSize,
  useDeleteRef,
  useDetectRefs,
  useScaleByHand,
  useScaleRefs,
} from "../api";
import { Warnings } from "../components";
import {
  notifyDone,
  notifyError,
  pct,
  pxSize,
  SCALE_INK,
  sceneLength,
  sceneUnit,
  size,
  unitFactor,
  type Units,
} from "../lib";
import { PhotoStage } from "./Stage";
import {
  closeReach,
  dist,
  edgeScale,
  GUIDE_ROWS,
  isTyping,
  kAtFn,
  niceLength,
  type Pt,
  scaleChanged,
  type StepProps,
  useSkip,
  useTouch,
} from "./tools";

type Tool = "ball" | "line" | "pan";
type Meta = Record<string, unknown>;

function refName(r: ScaleRef, units: Units): string {
  const m = r.meta as Meta;
  switch (r.kind) {
    case "line":
      return `Known length, ${Number(m.length_m).toFixed(2)} m`;
    case "aruco":
      return `Marker ${m.id ?? ""}, ${size(Number(m.marker_size_m), units)}`;
    default:
      if (m.edge === "top" || m.edge === "bottom") {
        return `${m.edge === "top" ? "Top" : "Bottom"} edge: scene ${sceneLength(Number(m.width_m), units)} wide`;
      }
      return "Scale set by hand";
  }
}

function RefShape({ r, n, scale, hot }: { r: ScaleRef; n: number; scale: number; hot: boolean }) {
  const m = r.meta as Meta;
  if (m.edge) return null; // a scale from scene widths: the guide shows it
  const w = hot ? 3.5 : 2;
  const tag = (x: number, y: number) => (
    <Label x={x} y={y}>
      <Tag fill={SCALE_INK} cornerRadius={3 / scale} />
      <Text text={String(n)} fontSize={13 / scale} padding={3 / scale} fill="#ffffff" fontStyle="bold" fontFamily="Barlow" />
    </Label>
  );
  const tick = 5 / scale;
  if (r.kind === "sphere") {
    const rx = Number(m.major_px ?? 0) / 2;
    const ry = Number(m.minor_px ?? 0) / 2;
    return (
      <Group listening={false}>
        <Ellipse x={r.x} y={r.y} radiusX={rx} radiusY={ry} rotation={Number(m.angle ?? 0)} stroke={SCALE_INK} strokeWidth={w}
          strokeScaleEnabled={false} fill={hot ? "rgba(208,22,127,0.2)" : undefined} />
        <Line points={[r.x - tick, r.y, r.x + tick, r.y]} stroke={SCALE_INK} strokeWidth={1.5} strokeScaleEnabled={false} />
        <Line points={[r.x, r.y - tick, r.x, r.y + tick]} stroke={SCALE_INK} strokeWidth={1.5} strokeScaleEnabled={false} />
        {tag(r.x + rx * 0.75 + 3 / scale, r.y - rx * 0.75 - 18 / scale)}
      </Group>
    );
  }
  if (r.kind === "line" && Array.isArray(m.p1) && Array.isArray(m.p2)) {
    const [x1, y1] = m.p1 as number[];
    const [x2, y2] = m.p2 as number[];
    const L = Math.hypot(x2 - x1, y2 - y1) || 1;
    const nx = (-(y2 - y1) / L) * (7 / scale);
    const ny = ((x2 - x1) / L) * (7 / scale);
    return (
      <Group listening={false}>
        <Line points={[x1, y1, x2, y2]} stroke={SCALE_INK} strokeWidth={w} strokeScaleEnabled={false} />
        <Line points={[x1 - nx, y1 - ny, x1 + nx, y1 + ny]} stroke={SCALE_INK} strokeWidth={2} strokeScaleEnabled={false} />
        <Line points={[x2 - nx, y2 - ny, x2 + nx, y2 + ny]} stroke={SCALE_INK} strokeWidth={2} strokeScaleEnabled={false} />
        {tag((x1 + x2) / 2 + nx * 1.6, (y1 + y2) / 2 + ny * 1.6)}
      </Group>
    );
  }
  if (r.kind === "aruco" && Array.isArray(m.corners)) {
    return (
      <Group listening={false}>
        <Line points={(m.corners as number[][]).flat()} closed stroke={SCALE_INK} strokeWidth={w} strokeScaleEnabled={false} />
        {tag(r.x, r.y)}
      </Group>
    );
  }
  return (
    <Group listening={false}>
      <Circle x={r.x} y={r.y} radius={6 / scale} stroke={SCALE_INK} strokeWidth={2} strokeScaleEnabled={false} />
      {tag(r.x + 8 / scale, r.y - 8 / scale)}
    </Group>
  );
}

const MODEL_TEXT: Record<string, string> = {
  constant: "The same scale is used across the whole photo. Add a second ball higher up the pile to measure how the scale changes with distance.",
  rows: "The scale changes from the bottom to the top of the photo: far rocks look smaller and are measured with a smaller scale.",
  affine: "The scale changes across the whole photo, and each reference checks the others.",
};

function FieldSummary({ field, units }: { field: ScaleField | undefined; units: Units }) {
  if (!field || !field.n_refs) return null;
  if (!field.ok) {
    return (
      <p className="small" style={{ color: "var(--bad)" }} role="alert">
        {field.error}
      </p>
    );
  }
  return (
    <section>
      <h3 className="h3">Scale across the photo</h3>
      <dl className="kv">
        <dt>Nearest part</dt>
        <dd>{pxSize(field.k_max, units)}</dd>
        <dt>Farthest part</dt>
        <dd>{pxSize(field.k_min, units)}</dd>
        {field.top_width_m != null ? (
          <>
            <dt>Scene width, top edge</dt>
            <dd>{sceneLength(field.top_width_m, units)}</dd>
          </>
        ) : null}
        {field.bottom_width_m != null ? (
          <>
            <dt>Scene width, bottom edge</dt>
            <dd>{sceneLength(field.bottom_width_m, units)}</dd>
          </>
        ) : null}
        {field.loo_rel != null ? (
          <>
            <dt>Cross-check</dt>
            <dd>within {pct(field.loo_rel)}</dd>
          </>
        ) : null}
      </dl>
      <p className="small muted" style={{ marginTop: 6 }}>{MODEL_TEXT[field.model ?? ""] ?? ""}</p>
      <Warnings items={field.warnings ?? []} />
    </section>
  );
}

/** The diameter of a placed ball: saved with Enter or on leaving the field. */
export function BallSize({ n, diameterM, units, onSave }: {
  n: number;
  diameterM: number;
  units: Units;
  onSave: (m: number) => void;
}) {
  const f = unitFactor(units);
  const dec = units === "in" ? 2 : 0;
  const shown = Number((diameterM * f).toFixed(dec));
  const [draft, setDraft] = useState<number | string>(shown);
  const save = () => {
    const v = Number(draft);
    if (!(v > 0)) setDraft(shown);
    else if (v !== shown) onSave(v / f);
  };
  return (
    <NumberInput className="ball-size" aria-label={`Diameter of ball ${n}`} suffix={` ${units}`} min={0} max={5 * f}
      decimalScale={dec} clampBehavior="strict" hideControls value={draft} onChange={setDraft} onBlur={save}
      onKeyDown={(e) => {
        if (e.key === "Enter") e.currentTarget.blur();
      }} />
  );
}

export function ScaleStep({ image, field, settings, units, view, setView, go }: StepProps) {
  const { data: refs } = useScaleRefs(image.id);
  const add = useAddRef(image.id);
  const del = useDeleteRef(image.id);
  const resize = useBallSize(image.id);
  const { data: inUse } = useAnalysis(image.current_analysis_id);
  const detect = useDetectRefs(image.id);
  const byHand = useScaleByHand(image.id);
  const { skip, busy: skipping } = useSkip(image.id, go);
  const touch = useTouch();
  // with a finger the photo starts as something to move: a swipe over it must not draw
  const [tool, setTool] = useState<Tool>(touch ? "pan" : settings.scale.kind === "line" ? "line" : "ball");
  const [diameterM, setDiameterM] = useState(settings.scale.sphere_diameter_m);
  const [lengthM, setLengthM] = useState(settings.scale.line_length_m);
  const [drag, setDrag] = useState<{ a: Pt; b: Pt } | null>(null);
  const dragStart = useRef<Pt | null>(null);
  const adding = useRef(false); // a double click must not mark a ball twice
  const [pending, setPending] = useState<{ a: Pt; b: Pt } | null>(null);
  const [hot, setHot] = useState<number | null>(null);
  const [guide, setGuide] = useState(true);
  // scale by hand: scene widths along the top and bottom edges, in metres, while the editor is open
  const [hand, setHand] = useState<{ top: number; bottom: number } | null>(null);
  const f = unitFactor(units);
  const su = sceneUnit(units);
  const W = image.width;
  const H = image.height;

  const onKey = useEffectEvent((e: KeyboardEvent) => {
    if (e.key === "Escape" && !isTyping(e)) {
      dragStart.current = null;
      setDrag(null);
      setPending(null);
    }
  });
  useEffect(() => {
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const addBall = async (at: Pt, how: { radius_px: number } | { reach_px: number }) => {
    if (adding.current) return;
    adding.current = true;
    try {
      const r = await add.mutateAsync({ kind: "sphere", cx: at.x, cy: at.y, diameter_m: diameterM, reach_px: 0, snap: true, ...how });
      if ((r.meta as Meta).snapped === false) notifyDone("No clear ball edge was found here, so the circle is used as drawn.");
    } catch (err) {
      notifyError(err, "Could not add the ball");
    } finally {
      adding.current = false;
    }
  };

  const resizeBall = (id: number, m: number, all: boolean) =>
    resize.mutate({ id, diameter_m: m, all_balls: all }, { onError: (e) => notifyError(e, "Could not change the diameter") });

  const onUp = async (pt: Pt, scale: number, evt: MouseEvent) => {
    const a = dragStart.current;
    dragStart.current = null;
    if (!a) return;
    const d = { a, b: pt };
    setDrag(null);
    const len = dist(d.a, d.b);
    if (len * scale < 6) {
      // a click, not a drag
      if (tool === "ball") await addBall(d.a, { reach_px: closeReach(evt) / scale });
      return;
    }
    if (tool === "line") {
      setPending(d);
      return;
    }
    await addBall(d.a, { radius_px: len });
  };

  const addLine = async (e: FormEvent) => {
    e.preventDefault();
    if (!pending) return;
    try {
      await add.mutateAsync({ kind: "line", x1: pending.a.x, y1: pending.a.y, x2: pending.b.x, y2: pending.b.y, length_m: lengthM });
      setPending(null);
    } catch (err) {
      notifyError(err, "Could not add the length");
    }
  };

  const find = async () => {
    try {
      const out = await detect.mutateAsync(
        settings.scale.kind === "aruco"
          ? { kind: "aruco", marker_size_m: settings.scale.aruco_marker_m, max_count: 4, replace: true }
          : { kind: "sphere", color: settings.scale.sphere_color, diameter_m: diameterM, max_count: 4, replace: true },
      );
      if (out.found) notifyDone(out.message || `Found ${out.found}`);
      else notifyError(out.message || "Nothing was found. Draw the balls by hand instead.");
    } catch (err) {
      notifyError(err, "The search failed");
    }
  };

  const openHand = () =>
    setHand({
      top: field?.top_width_m ?? settings.scale.default_top_width_m,
      bottom: field?.bottom_width_m ?? settings.scale.default_bottom_width_m,
    });
  const saveHand = (e: FormEvent) => {
    e.preventDefault();
    if (!hand) return;
    byHand.mutate(
      { top_width_m: hand.top, bottom_width_m: hand.bottom },
      {
        onSuccess: () => {
          setHand(null);
          notifyDone("Scale set by hand.");
        },
        onError: (err) => notifyError(err, "Could not set the scale"),
      },
    );
  };
  const handOk = !!hand && hand.top > 0 && hand.bottom > 0;
  // while the editor is open, the guide and the status bar show the scale being set
  const kAt = handOk ? edgeScale(W, H, hand.top, hand.bottom) : kAtFn(field);

  const residuals = field?.ok && field.n_refs >= 3 ? (field.residuals_rel ?? []) : [];
  const live = drag ?? pending;
  const balls = (refs ?? []).filter((r) => r.kind === "sphere").map((r) => Number((r.meta as Meta).diameter_m));
  const ballsDiffer = balls.some((m) => Math.abs(m - balls[0]) > 1e-6);
  const outdated = inUse?.status === "done" && scaleChanged(inUse.scale, field);
  const assumed = field?.ok && field.source === "default";
  const sceneInput = (label: string, m: number, onM: (m: number) => void) => (
    <NumberInput label={label} suffix={` ${su.unit}`} min={0.1} max={1000} decimalScale={2} step={0.5}
      value={Number((m * su.factor).toFixed(2))}
      onChange={(v) => {
        const n = Number(v);
        if (Number.isFinite(n) && n > 0) onM(n / su.factor);
      }} />
  );

  return (
    <div className="ws-body">
      <PhotoStage width={W} height={H} photo={urls.preview(image.id)} view={view} onView={setView}
        pan={tool === "pan"} cursor="crosshair" units={units} kAt={kAt}
        onDown={(pt) => {
          if (tool === "pan") return;
          setPending(null);
          dragStart.current = pt;
          setDrag({ a: pt, b: pt });
        }}
        onMove={(pt) => {
          const a = dragStart.current;
          if (a && pt) setDrag({ a, b: pt });
        }}
        onUp={onUp}
        onCancel={() => {
          dragStart.current = null;
          setDrag(null);
        }}>
        {(scale) => (
          <>
            {(guide || hand) && kAt ? (
              <ScaleGuide kAt={kAt} width={W} height={H} units={units} scale={scale} ballM={diameterM} />
            ) : null}
            {refs?.map((r, i) => (
              <RefShape key={r.id} r={r} n={i + 1} scale={scale} hot={hot === r.id} />
            ))}
            {live && tool === "ball" && drag ? (
              <Circle x={drag.a.x} y={drag.a.y} radius={dist(drag.a, drag.b)} stroke={SCALE_INK} strokeWidth={2}
                dash={[6, 4]} strokeScaleEnabled={false} listening={false} />
            ) : null}
            {live && tool === "line" ? (
              <Line points={[live.a.x, live.a.y, live.b.x, live.b.y]} stroke={SCALE_INK} strokeWidth={2} dash={[6, 4]}
                strokeScaleEnabled={false} listening={false} />
            ) : null}
          </>
        )}
      </PhotoStage>

      <aside className="side">
        <div>
          <h2 className="h2">Scale</h2>
          <p className="muted">
            Mark the scale objects so every fragment can be measured in {units === "in" ? "inches" : "millimetres"}. Two
            balls, one near and one far, give the change of scale with distance.
          </p>
        </div>

        {assumed ? (
          <div className="callout" role="note">
            <strong>Default scale in use</strong>
            <p className="small">
              No scale object was found, so the scene is assumed to be {sceneLength(field?.top_width_m, units)} wide
              along the top edge of the photo and {sceneLength(field?.bottom_width_m, units)} along the bottom edge.
              Compare the guide bars with the rocks; if they look wrong, set the scale by hand or mark the balls.
            </p>
          </div>
        ) : null}

        {outdated ? (
          <div className="callout" role="status">
            <strong>Run the detection again</strong>
            <p className="small">
              The scale has changed since this photo was measured. Its results keep the old scale until you detect the
              fragments again.
            </p>
            <div>
              <Button size="compact-sm" variant="default" onClick={() => go("detect")}>
                Go to Detect
              </Button>
            </div>
          </div>
        ) : null}

        <SegmentedControl fullWidth value={tool} onChange={(v) => setTool(v as Tool)}
          data={[
            { value: "ball", label: "Draw a ball" },
            { value: "line", label: "Known length" },
            { value: "pan", label: "Move photo" },
          ]} />

        {tool !== "line" ? (
          <div className="stack">
            <p className="small muted">
              {tool === "ball"
                ? `${touch ? "Tap" : "Click"} a ball: its outline is found by its colour (${settings.scale.sphere_color}). If that fails, drag from the centre of the ball to its edge.${touch ? " Zoom in with two fingers first." : ""}`
                : touch
                  ? "Drag to move the photo, and zoom with two fingers. To mark a ball, choose Draw a ball."
                  : "Drag to move the photo. Scroll to zoom."}
            </p>
            <NumberInput label="Ball diameter" description="For the balls you mark or find next." suffix={` ${units}`} min={1} decimalScale={units === "in" ? 2 : 0}
              value={Number((diameterM * f).toFixed(units === "in" ? 2 : 0))}
              onChange={(v) => {
                const n = Number(v);
                if (Number.isFinite(n) && n > 0) setDiameterM(n / f);
              }} />
            <Button color="scale" variant="light" leftSection={<IconFocus2 size={16} aria-hidden />} onClick={find}
              loading={detect.isPending}>
              {settings.scale.kind === "aruco" ? "Find markers automatically" : "Find balls automatically"}
            </Button>
          </div>
        ) : null}

        {tool === "line" ? (
          pending ? (
            <form className="stack" onSubmit={addLine}>
              <NumberInput label="Real length of the line you drew" suffix=" m" min={0.01} decimalScale={3} autoFocus
                value={lengthM} onChange={(v) => setLengthM(Number(v) || lengthM)} />
              <div style={{ display: "flex", gap: 8 }}>
                <Button type="submit" color="scale" loading={add.isPending}>
                  Add length
                </Button>
                <Button variant="default" onClick={() => setPending(null)}>
                  Cancel
                </Button>
              </div>
            </form>
          ) : (
            <p className="small muted">
              Drag along an object of known length lying on the rock surface, such as a survey rod or a bucket edge.
            </p>
          )
        ) : null}

        <section className="stack">
          <h3 className="h3" style={{ margin: 0 }}>
            Perspective
          </h3>
          <Switch label="Show the scale guide" checked={guide || !!hand} disabled={!!hand}
            onChange={(e) => setGuide(e.currentTarget.checked)} />
          <p className="small muted">
            A far rock looks smaller than a near rock of the same size, so the scale changes with height in the photo.
            The white bars have the same real length at every height; the dashed circles are the size of a scale ball
            there.
          </p>
          {hand ? (
            <form className="stack" onSubmit={saveHand}>
              <p className="small">
                How wide is the scene along the top edge and along the bottom edge of the photo? Judge it from things of
                known size (a truck, a bench, a person). The scale changes evenly in between.
              </p>
              {sceneInput("Scene width, top edge", hand.top, (m) => setHand({ ...hand, top: m }))}
              {sceneInput("Scene width, bottom edge", hand.bottom, (m) => setHand({ ...hand, bottom: m }))}
              <p className="small muted">This replaces the references below.</p>
              <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                <Button type="submit" color="scale" loading={byHand.isPending} disabled={!handOk}>
                  Use this scale
                </Button>
                <Button variant="default" onClick={() => setHand(null)}>
                  Cancel
                </Button>
                <Button variant="subtle" color="graphite"
                  onClick={() =>
                    setHand({ top: settings.scale.default_top_width_m, bottom: settings.scale.default_bottom_width_m })
                  }>
                  Default widths
                </Button>
              </div>
            </form>
          ) : (
            <Button variant="default" onClick={openHand}>
              Set the scale by hand
            </Button>
          )}
        </section>

        <section>
          <h3 className="h3">References</h3>
          {refs?.length ? (
            <ul className="list">
              {refs.map((r, i) => {
                const res = residuals[i];
                return (
                  <li key={r.id} onMouseEnter={() => setHot(r.id)} onMouseLeave={() => setHot(null)}>
                    <span className="ref-num">{i + 1}</span>
                    <div style={{ flex: 1, minWidth: 0 }}>
                      {r.kind === "sphere" ? (
                        <div className="ball-row">
                          <span>Ball</span>
                          <BallSize key={Number((r.meta as Meta).diameter_m)} n={i + 1} units={units}
                            diameterM={Number((r.meta as Meta).diameter_m)} onSave={(m) => resizeBall(r.id, m, false)} />
                          {ballsDiffer ? (
                            <Button size="compact-sm" variant="subtle" color="graphite" loading={resize.isPending}
                              onClick={() => resizeBall(r.id, Number((r.meta as Meta).diameter_m), true)}>
                              Apply to all balls
                            </Button>
                          ) : null}
                        </div>
                      ) : (
                        <div>{refName(r, units)}</div>
                      )}
                      <div className="small muted">
                        {pxSize(r.k, units)}
                        {r.source === "auto" ? ", found automatically" : r.source === "default" ? ", default scale" : ""}
                        {res != null ? `, agrees with the others within ${pct(Math.abs(res))}` : ""}
                      </div>
                    </div>
                    <ActionIcon variant="subtle" color="graphite" aria-label={`Delete reference ${i + 1}`}
                      onClick={() => del.mutate(r.id, { onError: (e) => notifyError(e) })}>
                      <IconTrash size={16} />
                    </ActionIcon>
                  </li>
                );
              })}
            </ul>
          ) : (
            <p className="small muted">No scale reference yet.</p>
          )}
        </section>

        <FieldSummary field={field} units={units} />

        <div className="side-foot stack">
          <Button fullWidth disabled={!field?.ok} onClick={() => go("area")}>
            Next: analysis area
          </Button>
          <Button fullWidth variant="subtle" color="graphite" loading={skipping}
            onClick={() => skip({ scale: true }, "area")}>
            Skip this step (use the default)
          </Button>
        </div>
      </aside>
    </div>
  );
}

/**
 * Bars of one real length at several heights of the photo, each with the scale ball's size beside it: how the
 * scale changes with distance. A rock as wide as a bar is that wide; a far rock looks smaller than a near one
 * of the same size, and the bars shrink with it.
 */
export function ScaleGuide({
  kAt,
  width,
  height,
  units,
  scale,
  ballM,
}: {
  kAt: (p: Pt) => number | null;
  width: number;
  height: number;
  units: Units;
  scale: number;
  ballM: number;
}) {
  const kMid = kAt({ x: width / 2, y: height / 2 });
  if (!kMid) return null;
  const bar = niceLength((0.16 * width) / kMid, units);
  const rows = GUIDE_ROWS.map((f) => {
    const y = f * (height - 1);
    return { y, k: kAt({ x: width / 2, y }) };
  }).filter((r): r is { y: number; k: number } => r.k != null);
  const fs = 13 / scale;
  const tick = 6 / scale;
  return (
    <Group listening={false}>
      {rows.map(({ y, k }) => {
        const half = (bar.m * k) / 2;
        const x1 = width / 2 - half;
        const x2 = width / 2 + half;
        const r = (ballM * k) / 2;
        const lines = (ink: string, w: number) => (
          <>
            <Line points={[x1, y, x2, y]} stroke={ink} strokeWidth={w} strokeScaleEnabled={false} />
            <Line points={[x1, y - tick, x1, y + tick]} stroke={ink} strokeWidth={w} strokeScaleEnabled={false} />
            <Line points={[x2, y - tick, x2, y + tick]} stroke={ink} strokeWidth={w} strokeScaleEnabled={false} />
          </>
        );
        return (
          <Group key={y}>
            {lines("rgba(0,0,0,0.7)", 4)}
            {lines("#ffffff", 2)}
            <Text x={x1} y={y - fs - 7 / scale} width={x2 - x1} align="center" text={bar.label} fontSize={fs}
              fontFamily="Barlow" fontStyle="bold" fill="#ffffff" stroke="rgba(0,0,0,0.75)" strokeWidth={3 / scale}
              fillAfterStrokeEnabled />
            <Circle x={x2 + 10 / scale + r} y={y} radius={r} stroke="rgba(0,0,0,0.6)" strokeWidth={3.5}
              strokeScaleEnabled={false} />
            <Circle x={x2 + 10 / scale + r} y={y} radius={r} stroke={SCALE_INK} strokeWidth={2} dash={[5, 3]}
              strokeScaleEnabled={false} />
          </Group>
        );
      })}
    </Group>
  );
}
