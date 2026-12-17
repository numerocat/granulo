import { ActionIcon, Button, Tooltip } from "@mantine/core";
import { useElementSize } from "@mantine/hooks";
import { IconArrowsMinimize, IconZoomIn, IconZoomOut } from "@tabler/icons-react";
import Konva from "konva";
import {
  type CSSProperties,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
  useEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import { Circle, Group, Image as KImage, Layer, Line, Stage } from "react-konva";
import { pxSize, type Units } from "../lib";
import { dist, isTyping, type PointerHub, type Pt, useHtmlImage, useTouch } from "./tools";

export interface View {
  scale: number; // screen px per photo px
  x: number;
  y: number;
}

/** Pointer callbacks get the point in photo pixels, the zoom, and the browser event (for modifier keys). */
type PointerFn = (p: Pt, scale: number, evt: MouseEvent) => void;

const TAP_SLOP = 8; // a finger that moves less than this (screen px) has tapped

/**
 * What the fingers on the photo are doing. One finger waits until it lifts (a tap) or moves: then it draws with the
 * tool, or moves the photo. Two fingers always zoom and move it.
 */
type Gesture =
  | { mode: "wait"; start: Pt; view: View }
  | { mode: "tool" }
  | { mode: "shape" } // dragging a handle, which Konva does
  | { mode: "pan"; start: Pt; view: View }
  | { mode: "pinch"; mid: Pt; gap: number; view: View };

/** A crosshair where the pointer is in the other pane. */
function PointerMark({ hub, pane, scale }: { hub: PointerHub; pane: string; scale: number }) {
  const s = useSyncExternalStore(hub.subscribe, hub.get);
  if (!s || s.pane === pane) return null;
  const { x, y } = s.p;
  const r = 10 / scale;
  const arm = (ink: string, w: number) => (
    <>
      <Circle x={x} y={y} radius={r} stroke={ink} strokeWidth={w} strokeScaleEnabled={false} />
      <Line points={[x - 2.2 * r, y, x - 0.5 * r, y]} stroke={ink} strokeWidth={w} strokeScaleEnabled={false} />
      <Line points={[x + 0.5 * r, y, x + 2.2 * r, y]} stroke={ink} strokeWidth={w} strokeScaleEnabled={false} />
      <Line points={[x, y - 2.2 * r, x, y - 0.5 * r]} stroke={ink} strokeWidth={w} strokeScaleEnabled={false} />
      <Line points={[x, y + 0.5 * r, x, y + 2.2 * r]} stroke={ink} strokeWidth={w} strokeScaleEnabled={false} />
    </>
  );
  return (
    <Group listening={false}>
      {arm("rgba(0,0,0,0.75)", 3.5)}
      {arm("#ffffff", 1.5)}
    </Group>
  );
}

/** Buttons for the shape being drawn: the same as Enter, Backspace and Esc. */
export function DrawActions({
  label,
  ready,
  onFinish,
  onBack,
  onClear,
}: {
  label: string;
  ready: boolean;
  onFinish: () => void;
  onBack: () => void;
  onClear: () => void;
}) {
  return (
    <div className="draw-actions">
      <Button size="xs" disabled={!ready} onClick={onFinish}>
        {label}
      </Button>
      <Button size="xs" variant="default" onClick={onBack}>
        Remove last point
      </Button>
      <Button size="xs" variant="subtle" color="graphite" onClick={onClear}>
        Start again
      </Button>
    </div>
  );
}

export interface PhotoStageProps {
  width: number; // photo px
  height: number;
  photo: string;
  overlay?: string | null;
  overlayOpacity?: number;
  view: View | null; // null = fit the photo
  onView: (v: View | null) => void;
  /** Dragging moves the photo (otherwise only with Space held). */
  pan?: boolean;
  cursor?: string;
  onDown?: PointerFn;
  onMove?: (p: Pt | null, scale: number) => void;
  onUp?: PointerFn;
  onDblClick?: PointerFn;
  /** A second finger landed while the first was drawing: drop what it drew. */
  onCancel?: () => void;
  /** The tool works with single taps, so a finger that drags moves the photo. */
  taps?: boolean;
  /** Local scale (px/m) at a photo point, for the status bar. */
  kAt?: (p: Pt) => number | null;
  units: Units;
  status?: ReactNode;
  /** Shapes drawn in photo pixels; `scale` converts screen sizes (e.g. 6 / scale). */
  children?: (scale: number) => ReactNode;
  /** Side-by-side panes: this pane's name and the shared pointer, to mark the spot pointed at in the other. */
  link?: { hub: PointerHub; pane: string };
  caption?: string;
  /** Zoom buttons (one set is enough when panes share the view). */
  tools?: boolean;
}

/**
 * The photo on a neutral surround, zoomable around the cursor. Everything inside is drawn in
 * photo pixels of the original image, whatever the size of the preview or overlay bitmaps.
 */
export function PhotoStage({
  width,
  height,
  photo,
  overlay,
  overlayOpacity = 1,
  view,
  onView,
  pan,
  cursor,
  onDown,
  onMove,
  onUp,
  onDblClick,
  onCancel,
  taps,
  kAt,
  units,
  status,
  children,
  link,
  caption,
  tools = true,
}: PhotoStageProps) {
  const { ref, width: cw, height: ch } = useElementSize<HTMLDivElement>();
  const photoImg = useHtmlImage(photo);
  const overlayImg = useHtmlImage(overlay, true);
  const [pos, setPos] = useState<Pt | null>(null);
  const [space, setSpace] = useState(false);
  const touch = useTouch();
  const fingers = useRef(new Map<number, Pt>());
  const gesture = useRef<Gesture | null>(null);
  const live = useRef<View | null>(null); // the view set by the gesture, which React may not have drawn yet
  const onShape = useRef(false);

  const fit = useMemo<View>(() => {
    const s = cw > 0 && ch > 0 ? Math.min(cw / width, ch / height) * 0.97 : 1;
    return { scale: s, x: (cw - width * s) / 2, y: (ch - height * s) / 2 };
  }, [cw, ch, width, height]);
  const v = view ?? fit;
  const panning = !!pan || space;

  useEffect(() => {
    const down = (e: KeyboardEvent) => {
      if (e.code === "Space" && !isTyping(e)) {
        e.preventDefault();
        setSpace(true);
      }
    };
    const up = (e: KeyboardEvent) => {
      if (e.code === "Space") setSpace(false);
    };
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
    };
  }, []);

  // Konva's transform is what is on screen right now; React's view state can lag behind it.
  const toPhoto = (stage: Konva.Stage | null): Pt | null => stage?.getRelativePointerPosition() ?? null;

  const limit = (scale: number) => Math.min(Math.max(scale, fit.scale * 0.5), Math.max(8, fit.scale));
  const zoom = (factor: number, at?: Pt) => {
    const c = at ?? { x: cw / 2, y: ch / 2 };
    const scale = limit(v.scale * factor);
    const mx = (c.x - v.x) / v.scale;
    const my = (c.y - v.y) / v.scale;
    onView({ scale, x: c.x - mx * scale, y: c.y - my * scale });
  };

  // --- fingers (the mouse and the pen go through Konva's own events below) ---
  const isFinger = (e: ReactPointerEvent) => e.pointerType === "touch" && (e.target as Element).tagName === "CANVAS";
  const screenPt = (e: ReactPointerEvent): Pt => {
    const r = e.currentTarget.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  };
  const under = (p: Pt, w: View): Pt => ({ x: (p.x - w.x) / w.scale, y: (p.y - w.y) / w.scale });
  const show = (w: View) => {
    live.current = w;
    onView(w);
  };
  const startPinch = () => {
    const [a, b] = [...fingers.current.values()];
    gesture.current = {
      mode: "pinch",
      mid: { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 },
      gap: Math.max(dist(a, b), 1),
      view: live.current ?? v,
    };
  };
  const point = (p: Pt | null, w: View) => {
    setPos(p);
    onMove?.(p, w.scale);
  };

  const fingerDown = (e: ReactPointerEvent) => {
    if (!isFinger(e)) return;
    if (e.isPrimary) fingers.current.clear(); // the first finger down: forget any that was never seen to lift
    const p = screenPt(e);
    fingers.current.set(e.pointerId, p);
    if (fingers.current.size === 1) {
      live.current = null;
      gesture.current = onShape.current ? { mode: "shape" } : { mode: "wait", start: p, view: v };
    } else if (fingers.current.size === 2 && gesture.current?.mode !== "shape") {
      if (gesture.current?.mode === "tool") onCancel?.();
      startPinch();
    }
  };
  const fingerMove = (e: ReactPointerEvent) => {
    if (!fingers.current.has(e.pointerId)) return;
    const p = screenPt(e);
    fingers.current.set(e.pointerId, p);
    const g = gesture.current;
    if (g?.mode === "wait" && dist(p, g.start) > TAP_SLOP) {
      if (pan || taps) gesture.current = { mode: "pan", start: g.start, view: g.view };
      else {
        gesture.current = { mode: "tool" };
        onDown?.(under(g.start, g.view), g.view.scale, e.nativeEvent);
      }
    }
    const now = gesture.current;
    if (now?.mode === "tool") point(under(p, v), v);
    else if (now?.mode === "pan") {
      show({ scale: now.view.scale, x: now.view.x + p.x - now.start.x, y: now.view.y + p.y - now.start.y });
    } else if (now?.mode === "pinch") {
      const [a, b] = [...fingers.current.values()];
      const scale = limit((now.view.scale * dist(a, b)) / now.gap);
      const at = under(now.mid, now.view);
      show({ scale, x: (a.x + b.x) / 2 - at.x * scale, y: (a.y + b.y) / 2 - at.y * scale });
    }
  };
  const fingerUp = (e: ReactPointerEvent) => {
    if (!fingers.current.delete(e.pointerId)) return;
    const g = gesture.current;
    const lifted = e.type === "pointerup";
    const p = screenPt(e);
    if (g?.mode === "wait" && lifted) {
      const at = under(g.start, g.view);
      point(at, g.view);
      if (!pan) {
        onDown?.(at, g.view.scale, e.nativeEvent);
        onUp?.(at, g.view.scale, e.nativeEvent);
      }
    } else if (g?.mode === "tool") {
      if (lifted) onUp?.(under(p, v), v.scale, e.nativeEvent);
      else onCancel?.();
    }
    const rest = [...fingers.current.values()];
    if (g?.mode === "pinch" && rest.length >= 2) startPinch();
    else if (g?.mode === "pinch" && rest.length === 1) {
      gesture.current = { mode: "pan", start: rest[0], view: live.current ?? v };
    } else if (!rest.length) gesture.current = null;
  };

  const inside = pos != null && pos.x >= 0 && pos.y >= 0 && pos.x < width && pos.y < height;
  const k = inside && kAt ? kAt(pos) : null;

  return (
    <div ref={ref} className="stage-wrap"
      style={{ cursor: panning ? "grab" : cursor, ["--photo-shape" as string]: width / height } as CSSProperties}
      onPointerDown={fingerDown} onPointerMove={fingerMove} onPointerUp={fingerUp} onPointerCancel={fingerUp}
      onPointerLeave={(e) => {
        if (e.pointerType === "touch") return; // a finger leaves when it lifts: keep what it pointed at
        setPos(null);
        onMove?.(null, v.scale);
        if (link && link.hub.get()?.pane === link.pane) link.hub.set(null);
      }}>
      {cw > 0 && ch > 0 ? (
        <Stage width={cw} height={ch} x={v.x} y={v.y} scaleX={v.scale} scaleY={v.scale} draggable={panning}
          onDragMove={(e) => {
            // live, so a pane that shares this view follows the drag
            const st = e.target.getStage();
            if (st && e.target === st && link) onView({ scale: v.scale, x: st.x(), y: st.y() });
          }}
          onDragEnd={(e) => {
            const st = e.target.getStage();
            if (st && e.target === st) onView({ scale: v.scale, x: st.x(), y: st.y() });
          }}
          onWheel={(e) => {
            e.evt.preventDefault();
            const p = e.target.getStage()?.getPointerPosition();
            zoom(e.evt.deltaY < 0 ? 1.2 : 1 / 1.2, p ?? undefined);
          }}
          onPointerDown={(e) => {
            const st = e.target.getStage();
            const finger = e.evt.pointerType === "touch";
            onShape.current = e.target !== st;
            st?.draggable(panning && !finger); // fingers move the photo above, with two-finger zoom
            if (finger || panning || e.evt.button !== 0) return;
            const p = toPhoto(st);
            if (p) onDown?.(p, v.scale, e.evt);
          }}
          onPointerMove={(e) => {
            if (e.evt.pointerType === "touch") return;
            const p = toPhoto(e.target.getStage());
            setPos(p);
            onMove?.(p, v.scale);
            if (link) link.hub.set(p ? { pane: link.pane, p } : null);
          }}
          onPointerUp={(e) => {
            if (panning || e.evt.pointerType === "touch") return;
            const p = toPhoto(e.target.getStage());
            if (p) onUp?.(p, v.scale, e.evt);
          }}
          onDblClick={(e) => {
            if (panning) return;
            const p = toPhoto(e.target.getStage());
            if (p) onDblClick?.(p, v.scale, e.evt);
          }}>
          <Layer listening={false} imageSmoothingEnabled={v.scale < 1.5}>
            {photoImg ? <KImage image={photoImg} width={width} height={height} /> : null}
            {overlayImg ? <KImage image={overlayImg} width={width} height={height} opacity={overlayOpacity} /> : null}
          </Layer>
          <Layer>{children?.(v.scale)}</Layer>
          {link ? (
            <Layer listening={false}>
              <PointerMark hub={link.hub} pane={link.pane} scale={v.scale} />
            </Layer>
          ) : null}
        </Stage>
      ) : null}
      {!photoImg ? <div className="stage-loading">Loading the photo</div> : null}
      {caption ? <div className="stage-caption">{caption}</div> : null}
      <div className="stage-tools" hidden={!tools}>
        <Tooltip label="Zoom in">
          <ActionIcon variant="default" size="lg" aria-label="Zoom in" onClick={() => zoom(1.4)}>
            <IconZoomIn size={18} />
          </ActionIcon>
        </Tooltip>
        <Tooltip label="Zoom out">
          <ActionIcon variant="default" size="lg" aria-label="Zoom out" onClick={() => zoom(1 / 1.4)}>
            <IconZoomOut size={18} />
          </ActionIcon>
        </Tooltip>
        <Tooltip label="Fit the photo">
          <ActionIcon variant="default" size="lg" aria-label="Fit the photo" onClick={() => onView(null)}>
            <IconArrowsMinimize size={18} />
          </ActionIcon>
        </Tooltip>
      </div>
      <div className="stage-status">
        <span className="dims">{inside ? `x ${Math.round(pos.x)}, y ${Math.round(pos.y)}` : `${width} x ${height} px`}</span>
        {k ? <span>{pxSize(k, units)}</span> : null}
        <span className="dims">Zoom {Math.round(v.scale * 100)}%</span>
        {status}
        <span className="hint">
          {touch ? "Two fingers zoom and move the photo" : "Scroll to zoom. Hold Space and drag to move the photo."}
        </span>
      </div>
    </div>
  );
}
