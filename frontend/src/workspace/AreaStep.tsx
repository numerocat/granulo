import { ActionIcon, Button, SegmentedControl } from "@mantine/core";
import { IconTrash, IconX } from "@tabler/icons-react";
import { useEffect, useEffectEvent, useRef, useState } from "react";
import { Circle, Group, Line, Rect } from "react-konva";
import { type AreaSuggestion, urls, useApplyDefaults, useAreaSuggestions, useUpdateImage } from "../api";
import { BRICK, notifyDone, notifyError, pct } from "../lib";
import { DrawActions, PhotoStage } from "./Stage";
import { closeReach, dist, isTyping, kAtFn, polygonArea, type Pt, type StepProps, useSkip, useTouch } from "./tools";

type Tool = "include" | "exclude" | "edit" | "pan";
type Poly = [number, number][];
type Which = "in" | "ex";

const SUGGEST_INK = "#ffd27a";
const HANDLE_INK = "#22d3ee";
const round1 = (v: number) => Math.round(v * 10) / 10;

const HELP: Record<Tool, string> = {
  include:
    "Click to place corners. Close the shape by clicking the first corner, double-clicking or pressing Enter. " +
    "Backspace removes the last corner; Esc starts again.",
  exclude:
    "Click to place corners around something to leave out. Close the shape by clicking the first corner, " +
    "double-clicking or pressing Enter.",
  edit:
    "Drag a corner to move it. Drag a small middle point to add a corner there. Alt-click a corner to remove it.",
  pan: "Drag to move the photo. Scroll to zoom.",
};
const HELP_TOUCH: Record<Tool, string> = {
  include: "Tap to place corners around the rocks to measure, then close the shape. Two fingers zoom in.",
  exclude: "Tap to place corners around something to leave out, then close the shape. Two fingers zoom in.",
  edit: "Drag a corner to move it, or a small middle point to add one. Tap a corner twice to remove it.",
  pan: "Drag to move the photo. Zoom with two fingers.",
};

export function AreaStep({ image, field, units, view, setView, go }: StepProps) {
  const update = useUpdateImage(image.id);
  const suggest = useAreaSuggestions(image.id);
  const defaults = useApplyDefaults(image.id);
  const { skip, busy: skipping } = useSkip(image.id, go);
  const include = (image.roi?.include ?? []) as Poly[];
  const exclude = (image.roi?.exclude ?? []) as Poly[];
  const labels = exclude.map((_, i) => image.roi?.exclude_labels?.[i] ?? "");
  const source = image.roi?.source;
  const [tool, setTool] = useState<Tool>(include.length || exclude.length ? "edit" : "include");
  const [pts, setPtsState] = useState<Pt[]>([]);
  const ptsRef = useRef<Pt[]>([]);
  const setPts = (next: Pt[]) => {
    ptsRef.current = next;
    setPtsState(next);
  };
  const [cursor, setCursor] = useState<Pt | null>(null);
  const [suggestions, setSuggestions] = useState<AreaSuggestion[] | null>(null);
  const [hot, setHot] = useState<string | null>(null);
  // a polygon whose corner is being dragged, drawn in place of the stored one until saved
  const [draft, setDraft] = useState<{ which: Which; i: number; poly: Poly } | null>(null);
  const lastScale = useRef(1);
  const touch = useTouch();
  const W = image.width;
  const H = image.height;
  const clamp = (p: Pt): Pt => ({ x: Math.min(Math.max(p.x, 0), W), y: Math.min(Math.max(p.y, 0), H) });
  const share = (poly: Poly) => polygonArea(poly) / (W * H);

  const save = (inc: Poly[], exc: Poly[], labs: string[]) =>
    update.mutate(
      { roi: { include: inc, exclude: exc, exclude_labels: labs } },
      { onError: (e) => notifyError(e, "Could not save the area"), onSettled: () => setDraft(null) },
    );
  const replacePoly = (which: Which, i: number, poly: Poly) => {
    if (which === "in") save(include.map((p, j) => (j === i ? poly : p)), exclude, labels);
    else save(include, exclude.map((p, j) => (j === i ? poly : p)), labels);
  };

  const finish = (points: Pt[], scale: number) => {
    // a double-click adds the last corner twice
    const clean = points.filter((q, i) => i === 0 || dist(q, points[i - 1]) * scale > 3);
    setPts([]);
    if (clean.length < 3) return;
    const poly: Poly = clean.map((q) => [round1(q.x), round1(q.y)]);
    if (tool === "include") save([...include, poly], exclude, labels);
    else save(include, [...exclude, poly], [...labels, ""]);
  };

  const onKey = useEffectEvent((e: KeyboardEvent) => {
    if (isTyping(e)) return;
    const cur = ptsRef.current;
    if (e.key === "Escape") setPts([]);
    else if (e.key === "Backspace" && cur.length) {
      e.preventDefault();
      setPts(cur.slice(0, -1));
    } else if (e.key === "Enter" && cur.length >= 3) finish(cur, lastScale.current);
  });
  useEffect(() => {
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const accept = (chosen: AreaSuggestion[]) => {
    save(include, [...exclude, ...chosen.map((s) => s.polygon as Poly)], [...labels, ...chosen.map((s) => s.label)]);
    setSuggestions((cur) => (cur ? cur.filter((s) => !chosen.includes(s)) : cur));
  };

  const findSuggestions = () =>
    suggest.mutate(undefined, {
      onSuccess: (out) => setSuggestions(out),
      onError: (e) => notifyError(e, "Could not look for things to leave out"),
    });

  const resetArea = () =>
    defaults.mutate(
      { area: true, replace: true },
      {
        onSuccess: (out) => {
          setSuggestions(null);
          if (out.messages.length) notifyDone(out.messages.join(" "), 7000);
        },
        onError: (e) => notifyError(e, "Could not reset the area"),
      },
    );

  const drawing = tool === "include" || tool === "exclude";
  const drawInk = tool === "include" ? "#ffffff" : BRICK;
  const flat = (poly: Poly) => poly.flat();
  const shown = (which: Which, i: number, poly: Poly) => (draft && draft.which === which && draft.i === i ? draft.poly : poly);

  /** Corner and middle-point handles of one polygon (Edit corners). */
  const handles = (which: Which, i: number, stored: Poly, scale: number) => {
    const poly = shown(which, i, stored);
    const ink = which === "in" ? "#ffffff" : HANDLE_INK;
    // corners close together on the screen get small handles, which grow as the photo is zoomed
    const gap =
      (stored.reduce((sum, [x, y], j) => {
        const [x2, y2] = stored[(j + 1) % stored.length];
        return sum + Math.hypot(x2 - x, y2 - y);
      }, 0) * scale) / stored.length;
    const r = Math.max(2, Math.min(touch ? 9 : 6, gap / 3));
    const reach = touch ? Math.max(8, Math.min(26, gap)) : "auto";
    const moveTo = (j: number, x: number, y: number, insert: boolean): Poly => {
      const q = clamp({ x, y });
      const p: [number, number] = [round1(q.x), round1(q.y)];
      const base = draft && draft.which === which && draft.i === i ? draft.poly : poly;
      return insert ? [...base.slice(0, j + 1), p, ...base.slice(j + 1)] : base.map((c, k) => (k === j ? p : c));
    };
    return (
      <Group key={`h${which}${i}`}>
        {stored.map(([x, y], j) => {
          // from the stored polygon, so a middle point stays put while it is dragged
          const [x2, y2] = stored[(j + 1) % stored.length];
          if (Math.hypot(x2 - x, y2 - y) * scale < (touch ? 36 : 20)) return null;
          return (
            <Circle key={`m${j}`} x={(x + x2) / 2} y={(y + y2) / 2} radius={(touch ? 6 : 4) / scale}
              fill="rgba(0,0,0,0.45)" stroke={ink} strokeWidth={1.5} strokeScaleEnabled={false} draggable
              hitStrokeWidth={reach}
              onDragStart={() => setDraft({ which, i, poly: moveTo(j, (x + x2) / 2, (y + y2) / 2, true) })}
              onDragMove={(e) => setDraft({ which, i, poly: moveTo(j + 1, e.target.x(), e.target.y(), false) })}
              onDragEnd={(e) => replacePoly(which, i, moveTo(j + 1, e.target.x(), e.target.y(), false))} />
          );
        })}
        {poly.map(([x, y], j) => (
          <Circle key={`c${j}`} x={x} y={y} radius={r / scale} fill={ink} stroke="#000000"
            strokeWidth={1.5} strokeScaleEnabled={false} draggable hitStrokeWidth={reach}
            onClick={(e) => {
              if (e.evt.altKey && poly.length > 3) replacePoly(which, i, poly.filter((_, k) => k !== j));
            }}
            onDblTap={() => {
              if (poly.length > 3) replacePoly(which, i, poly.filter((_, k) => k !== j));
            }}
            onDragMove={(e) => setDraft({ which, i, poly: moveTo(j, e.target.x(), e.target.y(), false) })}
            onDragEnd={(e) => replacePoly(which, i, moveTo(j, e.target.x(), e.target.y(), false))} />
        ))}
      </Group>
    );
  };

  return (
    <div className="ws-body">
      <PhotoStage width={W} height={H} photo={urls.preview(image.id)} view={view} onView={setView} pan={tool === "pan"}
        cursor={drawing ? "crosshair" : "default"} units={units} kAt={kAtFn(field)} taps
        onDown={(pt, scale, evt) => {
          lastScale.current = scale;
          if (!drawing) return;
          const q = clamp(pt);
          const cur = ptsRef.current;
          if (cur.length >= 3 && dist(q, cur[0]) * scale < closeReach(evt)) finish(cur, scale);
          else setPts([...cur, q]);
        }}
        onDblClick={(_pt, scale) => {
          // Konva reports any two clicks within 400 ms as a double-click; a real one puts both
          // clicks on one spot, so its last two corners coincide.
          const cur = ptsRef.current;
          const n = cur.length;
          if (drawing && n >= 4 && dist(cur[n - 1], cur[n - 2]) * scale < 6) finish(cur, scale);
        }}
        onMove={(pt, scale) => {
          lastScale.current = scale;
          setCursor(pt ? clamp(pt) : null);
        }}>
        {(scale) => (
          <>
            {include.length ? (
              <Group listening={false}>
                <Rect x={0} y={0} width={W} height={H} fill="#000000" opacity={0.5} />
                {include.map((poly, i) => (
                  <Line key={i} points={flat(shown("in", i, poly))} closed fill="#000000"
                    globalCompositeOperation="destination-out" />
                ))}
              </Group>
            ) : null}
            {include.map((poly, i) => (
              <Line key={`in${i}`} points={flat(shown("in", i, poly))} closed stroke="#ffffff"
                strokeWidth={hot === `in${i}` ? 4 : 2} strokeScaleEnabled={false} listening={false} />
            ))}
            {exclude.map((poly, i) => (
              <Line key={`ex${i}`} points={flat(shown("ex", i, poly))} closed stroke={BRICK} fill="rgba(179,38,30,0.3)"
                strokeWidth={hot === `ex${i}` ? 4 : 2} strokeScaleEnabled={false} listening={false} />
            ))}
            {suggestions?.map((s, i) => (
              <Line key={`sg${i}`} points={flat(s.polygon as Poly)} closed stroke={SUGGEST_INK} dash={[8, 5]}
                fill={hot === `sg${i}` ? "rgba(255,210,122,0.35)" : "rgba(255,210,122,0.15)"} strokeWidth={2}
                strokeScaleEnabled={false} listening={false} />
            ))}
            {tool === "edit" ? (
              <>
                {include.map((poly, i) => handles("in", i, poly, scale))}
                {exclude.map((poly, i) => handles("ex", i, poly, scale))}
              </>
            ) : null}
            {pts.length ? (
              <Line points={[...pts.flatMap((q) => [q.x, q.y]), ...(cursor ? [cursor.x, cursor.y] : [])]} stroke={drawInk}
                strokeWidth={2} dash={[6, 4]} strokeScaleEnabled={false} listening={false} />
            ) : null}
            {pts.map((q, i) => (
              <Circle key={i} x={q.x} y={q.y} radius={(i === 0 ? 6 : 4) / scale} fill={i === 0 ? drawInk : "#000000"}
                stroke={i === 0 ? "#000000" : drawInk} strokeWidth={1.5} strokeScaleEnabled={false} listening={false} />
            ))}
          </>
        )}
      </PhotoStage>

      <aside className="side">
        <div>
          <h2 className="h2">Analysis area</h2>
          <p className="muted">
            Outline the muckpile surface to measure. Leave out people, machines, sky, road, and rock too far away to
            see clearly.
          </p>
        </div>

        {source === "default" ? (
          <div className="callout" role="note">
            <strong>Default area</strong>
            <p className="small">
              The whole photo,{" "}
              {exclude.length
                ? `leaving out ${exclude.length === 1 ? "one area" : `${exclude.length} areas`} found automatically.`
                : "as nothing to leave out was found."}{" "}
              Keep it, or change it: drag the corners, add outlines or delete them.
            </p>
          </div>
        ) : null}

        <SegmentedControl fullWidth value={tool}
          onChange={(v) => {
            setTool(v as Tool);
            setPts([]);
          }}
          data={[
            { value: "include", label: "Outline" },
            { value: "exclude", label: "Leave out" },
            { value: "edit", label: "Edit corners" },
            { value: "pan", label: "Move" },
          ]} />
        <p className="small muted">{(touch ? HELP_TOUCH : HELP)[tool]}</p>
        {drawing && pts.length ? (
          <DrawActions label="Close the shape" ready={pts.length >= 3} onFinish={() => finish(pts, lastScale.current)}
            onBack={() => setPts(pts.slice(0, -1))} onClear={() => setPts([])} />
        ) : null}

        <section className="stack">
          <h3 className="h3">Things to leave out</h3>
          <Button variant="default" onClick={findSuggestions} loading={suggest.isPending}>
            Find things to leave out
          </Button>
          {suggestions ? (
            suggestions.length ? (
              <>
                <ul className="list">
                  {suggestions.map((s, i) => (
                    <li key={`${s.kind}-${i}`} onMouseEnter={() => setHot(`sg${i}`)} onMouseLeave={() => setHot(null)}>
                      <span className="swatch" style={{ background: SUGGEST_INK }} aria-hidden />
                      <div style={{ flex: 1, minWidth: 0 }}>
                        <div>{s.label}</div>
                        <div className="small muted">{pct(s.area_frac)} of the photo</div>
                      </div>
                      <Button size="compact-sm" variant="default" disabled={update.isPending} onClick={() => accept([s])}>
                        Leave out
                      </Button>
                      <ActionIcon variant="subtle" color="graphite" aria-label={`Ignore ${s.label}`}
                        onClick={() => setSuggestions(suggestions.filter((x) => x !== s))}>
                        <IconX size={16} />
                      </ActionIcon>
                    </li>
                  ))}
                </ul>
                {suggestions.length > 1 ? (
                  <Button variant="default" disabled={update.isPending} onClick={() => accept(suggestions)}>
                    Leave all {suggestions.length} out
                  </Button>
                ) : null}
              </>
            ) : (
              <p className="small muted">Nothing more to leave out was found.</p>
            )
          ) : null}
        </section>

        <section>
          <div className="row-between">
            <h3 className="h3" style={{ margin: 0 }}>
              Area
            </h3>
            {source !== "default" ? (
              <Button size="compact-sm" variant="subtle" color="graphite" onClick={resetArea} loading={defaults.isPending}>
                Reset to default
              </Button>
            ) : null}
          </div>
          {include.length || exclude.length ? (
            <ul className="list" style={{ marginTop: 8 }}>
              {include.map((poly, i) => (
                <li key={`in${i}`} onMouseEnter={() => setHot(`in${i}`)} onMouseLeave={() => setHot(null)}>
                  <span className="swatch" style={{ background: "#ffffff", border: "1px solid var(--ink-3)" }} aria-hidden />
                  <div style={{ flex: 1 }}>
                    <div>Measured area {include.length > 1 ? i + 1 : ""}</div>
                    <div className="small muted">{pct(share(poly))} of the photo</div>
                  </div>
                  <ActionIcon variant="subtle" color="graphite" aria-label="Delete this outline"
                    onClick={() => save(include.filter((_, j) => j !== i), exclude, labels)}>
                    <IconTrash size={16} />
                  </ActionIcon>
                </li>
              ))}
              {exclude.map((poly, i) => (
                <li key={`ex${i}`} onMouseEnter={() => setHot(`ex${i}`)} onMouseLeave={() => setHot(null)}>
                  <span className="swatch" style={{ background: BRICK }} aria-hidden />
                  <div style={{ flex: 1 }}>
                    <div>{labels[i] || `Left out ${exclude.length > 1 ? i + 1 : ""}`}</div>
                    <div className="small muted">{pct(share(poly))} of the photo</div>
                  </div>
                  <ActionIcon variant="subtle" color="graphite" aria-label="Delete this left-out area"
                    onClick={() => save(include, exclude.filter((_, j) => j !== i), labels.filter((_, j) => j !== i))}>
                    <IconTrash size={16} />
                  </ActionIcon>
                </li>
              ))}
            </ul>
          ) : (
            <p className="small muted" style={{ marginTop: 8 }}>No outline, so the whole photo will be measured.</p>
          )}
        </section>

        <div className="side-foot stack">
          <Button fullWidth onClick={() => go("detect")}>
            Next: detect fragments
          </Button>
          <Button fullWidth variant="subtle" color="graphite" loading={skipping}
            onClick={() => skip({ area: true }, "detect")}>
            Skip this step (use the default)
          </Button>
        </div>
      </aside>
    </div>
  );
}
