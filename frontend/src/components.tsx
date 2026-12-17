import {
  Button,
  Checkbox,
  Loader,
  Menu,
  NumberInput,
  Radio,
  SegmentedControl,
  Select,
  Text,
  TextInput,
  Tooltip,
} from "@mantine/core";
import {
  IconAlertTriangle,
  IconChartLine,
  IconChevronDown,
  IconCircleCheck,
  IconCircleDashed,
  IconClockHour4,
  IconDownload,
  IconFileSpreadsheet,
  IconFileTypeCsv,
  IconJson,
  IconPrinter,
  IconRuler2,
  IconSettings,
} from "@tabler/icons-react";
import { type FormEvent, Fragment, type ReactNode, useState } from "react";
import { isRouteErrorResponse, Link, NavLink, Outlet, useRouteError } from "react-router";
import {
  type AnalysisSettings,
  type ImageRec,
  type Job,
  type Results,
  type Schemas,
  type SieveRef,
  urls,
  useEngines,
  useJob,
  useJobEvents,
  useModels,
} from "./api";
import { GradingChart, type PhotoSeries, type ReadOff } from "./charts";
import {
  engineNote,
  engineOptions,
  MODEL_COLORS,
  MODEL_NAMES,
  pct,
  plural,
  sceneUnit,
  sieveSeries,
  size,
  sizeNumber,
  unitFactor,
  type Units,
} from "./lib";

export function Loading({ label = "Loading" }: { label?: string }) {
  return (
    <div style={{ display: "flex", gap: 10, alignItems: "center", padding: "40px 0" }} className="muted">
      <Loader size="sm" color="graphite" />
      {label}
    </div>
  );
}

export function LoadError({ error }: { error: unknown }) {
  return (
    <p style={{ color: "var(--bad)" }} role="alert">
      {error instanceof Error ? error.message : "Could not load this page."}
    </p>
  );
}

export function Empty({ title, children, action }: { title: string; children?: ReactNode; action?: ReactNode }) {
  return (
    <div className="panel empty">
      <h2 className="h2">{title}</h2>
      {children ? <p className="muted">{children}</p> : null}
      {action}
    </div>
  );
}

const ICON = 16;

/** What a photo needs next, or how its analysis is going (icon + words, never colour alone). */
export function PhotoStatus({ image, fragments }: { image: ImageRec; fragments?: number | null }) {
  const { data: job } = useJob(image.job);
  const status = job && (job.status === "queued" || job.status === "running") ? job.status : image.status;
  return <StatusLine status={status} job={job} nRefs={image.n_refs} fragments={fragments} />;
}

export function StatusLine({
  status,
  job,
  nRefs,
  fragments,
}: {
  status: string;
  job?: Job | null;
  nRefs?: number;
  fragments?: number | null;
}) {
  const row = (icon: ReactNode, text: ReactNode, color = "var(--ink-2)") => (
    <span style={{ display: "inline-flex", alignItems: "center", gap: 6, color }} className="small">
      {icon}
      {text}
    </span>
  );
  switch (status) {
    case "queued":
      return row(<IconClockHour4 size={ICON} aria-hidden />, "Waiting to start");
    case "running":
      return row(
        <Loader size={12} color="var(--run)" aria-hidden />,
        `${job?.message || "Detecting"} ${job ? Math.round(job.progress * 100) : 0}%`,
        "var(--run)",
      );
    case "done":
      return row(<IconCircleCheck size={ICON} aria-hidden />, fragments != null ? plural(fragments, "fragment") : "Done", "var(--ok)");
    case "failed":
      return row(<IconAlertTriangle size={ICON} aria-hidden />, job?.error ? `Failed: ${job.error}` : "Failed", "var(--bad)");
    case "cancelled":
      return row(<IconCircleDashed size={ICON} aria-hidden />, "Cancelled");
    default:
      return nRefs
        ? row(<IconCircleDashed size={ICON} aria-hidden />, "Scale set, ready to detect")
        : row(<IconRuler2 size={ICON} aria-hidden color="var(--scale)" />, "Needs a scale");
  }
}

export interface Crumb {
  label: string;
  to?: string;
}

export function Logo({ size = 22 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden>
      <rect width="32" height="32" rx="6" fill="#2E3236" />
      <path d="M5 25 C 11 25, 13 9, 27 7" fill="none" stroke="#F2F4F1" strokeWidth="2.6" strokeLinecap="round" />
      <circle cx="23" cy="22" r="4.2" fill="#D0167F" />
    </svg>
  );
}

export function Frame({ crumbs = [], children }: { crumbs?: Crumb[]; children: ReactNode }) {
  return (
    <>
      <header className="topbar">
        <Link to="/" className="wordmark">
          <Logo />
          <span className={crumbs.length ? "wordmark-text" : undefined}>Granulo</span>
        </Link>
        {crumbs.length ? (
          <nav className="crumbs" aria-label="Breadcrumb">
            {crumbs.map((c, i) => (
              <Fragment key={`${i}-${c.label}`}>
                {i > 0 ? (
                  <span aria-hidden className="sep">
                    /
                  </span>
                ) : null}
                {c.to && i < crumbs.length - 1 ? (
                  <Link to={c.to}>{c.label}</Link>
                ) : (
                  <span className="here" aria-current="page">
                    {c.label}
                  </span>
                )}
              </Fragment>
            ))}
          </nav>
        ) : null}
        <nav className="toplinks" aria-label="Site">
          <NavLink to="/trends" className="toplink">
            <IconChartLine size={16} aria-hidden />
            <span className="toplink-text">Trends</span>
          </NavLink>
          <NavLink to="/settings" className="toplink">
            <IconSettings size={16} aria-hidden />
            <span className="toplink-text">Site settings</span>
          </NavLink>
        </nav>
      </header>
      {children}
    </>
  );
}

type Value = Schemas["ValueOut"];

function estimateNote(v: Value, primaryName: string) {
  return v.source === "model" ? `Estimated from the ${primaryName} fit, outside the measured range` : undefined;
}

/** The four results: P80, P50, mean size and fines. */
export function MainResults({ results, settings, units }: { results: Results; settings: AnalysisSettings; units: Units }) {
  const primaryName = MODEL_NAMES[results.primary] ?? results.primary;
  const none: Value = { value: null, source: "none" };
  const items: { key: string; label: string; v: Value; share?: boolean }[] = [
    { key: "P80", label: "P80", v: results.sizes.P80 ?? none },
    { key: "P50", label: "P50", v: results.sizes.P50 ?? none },
    { key: "mean", label: "Mean size", v: results.mean },
    { key: "fines", label: `Fines, under ${size(settings.report.fines_m, units)}`, v: results.fines, share: true },
  ];
  return (
    <dl className="sizes" style={{ ["--cols" as string]: items.length }}>
      {items.map(({ key, label, v, share }) => {
        const note = estimateNote(v, primaryName);
        const body = (
          <dd className={note ? "estimated" : undefined} tabIndex={note ? 0 : undefined}>
            {note ? "≈" : ""}
            {share ? pct(v.value) : sizeNumber(v.value, units)}
            {share ? null : <span className="unit">{units}</span>}
          </dd>
        );
        return (
          <div key={key}>
            <dt>{label}</dt>
            {note ? (
              <Tooltip label={note} withArrow events={{ hover: true, focus: true, touch: true }} multiline maw={260}>
                {body}
              </Tooltip>
            ) : (
              body
            )}
          </div>
        );
      })}
    </dl>
  );
}

function paramText(fit: Schemas["FitOut"], model: Schemas["DistributionModelOut"] | undefined, units: Units) {
  return Object.entries(fit.params)
    .map(([k, v]) => {
      const spec = model?.params.find((p) => p.name === k);
      const label = spec?.label || k;
      if (v == null) return `${label} -`;
      if (spec?.is_size) return `${label} ${size(v, units)}`;
      if (spec?.unit === "fraction") return `${label} ${pct(v)}`;
      return `${label} ${Number(v.toPrecision(3))}`;
    })
    .join(", ");
}

export const BEST_FIT = "best";

/**
 * Fitted models with goodness of fit, best fit first; choose which are fitted and which one is primary
 * (`primarySetting` "best" = the best fit, chosen automatically).
 */
export function FitsTable({
  results,
  units,
  enabled,
  primarySetting,
  onChange,
  busy,
}: {
  results: Results;
  units: Units;
  enabled?: string[];
  primarySetting?: string;
  onChange?: (next: { models: string[]; primary: string }) => void;
  busy?: boolean;
}) {
  const { data: models } = useModels();
  const registry = models?.map((m) => m.key) ?? Object.keys(results.fits);
  const rank = (k: string) => results.fits[k]?.rank ?? Number.POSITIVE_INFINITY;
  const all = [...registry].sort((a, b) => rank(a) - rank(b) || registry.indexOf(a) - registry.indexOf(b));
  const on = enabled ?? Object.keys(results.fits);
  const chosen = primarySetting ?? results.primary;
  const auto = chosen === BEST_FIT;
  return (
    <div className="stack">
      <table className="data-table">
        <thead>
          <tr>
            {onChange ? <th style={{ width: 64 }}>Primary</th> : null}
            <th className="r wide-only" style={{ width: 40 }}>Rank</th>
            <th>Model</th>
            <th className="wide-only">Parameters</th>
            <th className="r">R²</th>
            <th className="r">RMSE</th>
          </tr>
        </thead>
        <tbody>
          {onChange ? (
            <tr>
              <td>
                <Radio aria-label="Use the best fit as the primary model" checked={auto} disabled={busy}
                  onChange={() => onChange({ models: on, primary: BEST_FIT })} />
              </td>
              <td className="wide-only" />
              <td colSpan={4}>
                Best fit, chosen automatically
                {results.best ? <span className="muted">: {MODEL_NAMES[results.best] ?? results.best} now</span> : null}
              </td>
            </tr>
          ) : null}
        {all.map((key) => {
          const fit = results.fits[key];
          const spec = models?.find((m) => m.key === key);
          const name = MODEL_NAMES[key] ?? spec?.name ?? key;
          const isOn = on.includes(key);
          const params = !fit ? (
            <span className="muted">Not fitted</span>
          ) : fit.success ? (
            paramText(fit, spec, units)
          ) : (
            <span className="muted">{fit.message || "Did not converge"}</span>
          );
          return (
            <tr key={key}>
              {onChange ? (
                <td>
                  <Radio
                    aria-label={`Use ${name} as the primary model`}
                    checked={!auto && chosen === key}
                    disabled={busy || !isOn}
                    onChange={() => onChange({ models: on, primary: key })}
                  />
                </td>
              ) : null}
              <td className="r num wide-only">{fit?.rank ?? "-"}</td>
              <td>
                <div className="model-name">
                  {onChange ? (
                    <Checkbox
                      size="xs"
                      aria-label={`Fit ${name}`}
                      checked={isOn}
                      disabled={busy || (isOn && on.length === 1) || (!auto && chosen === key)}
                      onChange={(e) =>
                        onChange({
                          models: e.currentTarget.checked ? [...on, key] : on.filter((k) => k !== key),
                          primary: chosen,
                        })
                      }
                    />
                  ) : null}
                  <svg width="16" height="8" aria-hidden>
                    <line x1="1" y1="4" x2="15" y2="4" stroke={MODEL_COLORS[key] ?? "var(--ink-2)"} strokeWidth="2" />
                  </svg>
                  <span>{name}</span>
                  {key === results.best ? <span className="badge">Best fit</span> : null}
                  {key === results.primary ? <span className="badge badge-ink">Primary</span> : null}
                </div>
                <div className="small muted narrow-only">{params}</div>
              </td>
              <td className="small wide-only">{params}</td>
              <td className="r">{fit?.success && fit.r2 != null ? fit.r2.toFixed(3) : "-"}</td>
              <td className="r">{fit?.success && fit.rmse != null ? pct(fit.rmse, 1) : "-"}</td>
            </tr>
          );
        })}
        </tbody>
      </table>
      <p className="small muted" style={{ margin: 0 }}>
        All models are judged on the same points of the measured curve; rank 1 fits it best (lowest RMSE, the typical
        gap in % passing). Only an exact tie goes to the model with fewer parameters: Kuz-Ram is the same curve as
        Rosin-Rammler, written with the median x50.
      </p>
    </div>
  );
}

/** Grading chart for a results payload (one photo or several merged). */
export function ResultsChart({
  results,
  units,
  title,
  settings,
  photos,
  reference,
}: {
  results: Results;
  units: Units;
  title: string;
  settings?: AnalysisSettings;
  photos?: PhotoSeries[];
  reference?: SieveRef[];
}) {
  const c = results.curve;
  const models = Object.entries(results.fits)
    .filter(([, f]) => f.success && f.curve)
    .sort(([a], [b]) => (a === results.primary ? -1 : b === results.primary ? 1 : 0))
    .map(([key, f]) => ({
      key,
      label: MODEL_NAMES[key] ?? f.name,
      color: MODEL_COLORS[key] ?? "#666666",
      passing: f.curve,
      primary: key === results.primary,
    }));
  const readOffs: ReadOff[] = (["P50", "P80"] as const).map((k) => ({
    label: k,
    q: k === "P50" ? 0.5 : 0.8,
    value: results.sizes[k]?.value,
    estimated: results.sizes[k]?.source === "model",
  }));
  const thresholds = settings ? [{ label: "Fines", size: settings.report.fines_m }] : [];
  return (
    <GradingChart
      key={`${results.primary}-${models.length}`}
      title={title}
      sizes={c.sizes}
      measured={c.passing.map((p, i) => (c.measured[i] ? p : null))}
      xMin={c.x_min}
      xMax={c.x_max}
      models={models}
      band={results.band}
      photos={photos}
      points={sieveSeries(reference)}
      readOffs={readOffs}
      thresholds={thresholds}
      units={units}
    />
  );
}

export function Warnings({ items }: { items: string[] }) {
  const unique = [...new Set(items)].filter(Boolean);
  if (!unique.length) return null;
  return (
    <ul style={{ margin: 0, paddingLeft: 18, color: "var(--warn)" }} className="small">
      {unique.map((w) => (
        <li key={w}>{w}</li>
      ))}
    </ul>
  );
}

const CSV_TABLES = [
  { table: "curve", label: "Grading curve", note: "Measured, fitted and predicted passing by size" },
  { table: "photos", label: "Photos", note: "One row per photo" },
  { table: "fragments", label: "Fragments", note: "Every fragment's measurements" },
  { table: "records", label: "Imported data", note: "Payload, sieving, design records" },
] as const;

/** Printable report and downloads of a project's results. */
export function ProjectExports({ projectId, ready }: { projectId: number; ready: boolean }) {
  if (!ready) {
    return (
      <div className="project-actions">
        <Tooltip label="Analyse a photo first: there are no results to export yet.">
          <span>
            <Button size="xs" variant="default" disabled leftSection={<IconPrinter size={16} />}>
              Report
            </Button>
          </span>
        </Tooltip>
        <Tooltip label="Analyse a photo first: there are no results to export yet.">
          <span>
            <Button size="xs" variant="default" disabled leftSection={<IconDownload size={16} />}>
              Export
            </Button>
          </span>
        </Tooltip>
      </div>
    );
  }
  return (
    <div className="project-actions">
      <Button component="a" href={urls.report(projectId)} target="_blank" rel="noopener" size="xs" variant="default"
        leftSection={<IconPrinter size={16} />}>
        Report
      </Button>
      <Menu position="bottom-start" width={290} withinPortal>
        <Menu.Target>
          <Button size="xs" variant="default" leftSection={<IconDownload size={16} />}
            rightSection={<IconChevronDown size={14} />}>
            Export
          </Button>
        </Menu.Target>
        <Menu.Dropdown>
          <Menu.Item component="a" href={urls.exportXlsx(projectId)} download
            leftSection={<IconFileSpreadsheet size={16} />}>
            Excel workbook
            <Text size="xs" c="dimmed">Summary, curve with chart, photos, fragments, data</Text>
          </Menu.Item>
          <Menu.Label>CSV tables</Menu.Label>
          {CSV_TABLES.map((t) => (
            <Menu.Item key={t.table} component="a" href={urls.exportCsv(projectId, t.table)} download
              leftSection={<IconFileTypeCsv size={16} />}>
              {t.label}
              <Text size="xs" c="dimmed">{t.note}</Text>
            </Menu.Item>
          ))}
          <Menu.Divider />
          <Menu.Item component="a" href={urls.exportJson(projectId)} download leftSection={<IconJson size={16} />}>
            All data (JSON)
            <Text size="xs" c="dimmed">For other software; sizes in metres</Text>
          </Menu.Item>
        </Menu.Dropdown>
      </Menu>
    </div>
  );
}

type S = AnalysisSettings;

const SCALE_KINDS = [
  { value: "sphere", label: "Two balls (recommended)" },
  { value: "line", label: "Known length (rod, bucket width)" },
  { value: "aruco", label: "ArUco markers" },
];
const BALL_COLOURS = ["magenta", "blue", "orange", "red", "yellow", "green"].map((c) => ({
  value: c,
  label: c[0].toUpperCase() + c.slice(1),
}));
const SCALE_MODELS = [
  { value: "auto", label: "Automatic, from the number of references" },
  { value: "constant", label: "Same scale everywhere" },
  { value: "rows", label: "Changes from bottom to top" },
  { value: "affine", label: "Changes across the whole photo" },
];
const SIZE_METRICS = [
  { value: "minor", label: "Ellipse minor axis (close to sieve size)" },
  { value: "ecd", label: "Equivalent circle diameter" },
  { value: "feret_min", label: "Minimum Feret diameter" },
  { value: "feret_max", label: "Maximum Feret diameter" },
  { value: "major", label: "Ellipse major axis" },
];
const WEIGHTING = [
  { value: "area", label: "Projected area (Delesse principle)" },
  { value: "volume", label: "Ellipsoid volume" },
];
const FINES = [
  { value: "local_delesse", label: "Estimate from the unresolved surface (recommended)" },
  { value: "resolved", label: "Resolved fragments only" },
  { value: "model", label: "Extend the primary model" },
  { value: "manual", label: "Fixed fines fraction" },
];
const FIT_METHODS = [
  { value: "lsq", label: "Least squares on the curve" },
  { value: "mle", label: "Maximum likelihood on the fragments" },
];
const MERGE = [
  { value: "pooled", label: "Pool all fragments by measured area (recommended)" },
  { value: "equal", label: "Each photo counts the same" },
  { value: "weighted", label: "Weight each photo, e.g. by tonnage" },
];

function Group({ title, children }: { title: string; children: ReactNode }) {
  return (
    <fieldset className="form-group">
      <legend className="h3">{title}</legend>
      <div className="form-fields">{children}</div>
    </fieldset>
  );
}

const num = (v: number | string, fallback: number) => {
  const n = typeof v === "number" ? v : Number.parseFloat(v);
  return Number.isFinite(n) ? n : fallback;
};

/**
 * Analysis settings. Used for the site defaults and for one project's overrides; the parent
 * remounts it (key) after a save so the draft starts from the stored values.
 */
export function SettingsForm({
  value,
  onSave,
  saving,
  extraActions,
}: {
  value: S;
  onSave: (next: S) => void;
  saving?: boolean;
  extraActions?: ReactNode;
}) {
  const [d, setD] = useState<S>(value);
  const { data: engines } = useEngines();
  const { data: models } = useModels();
  const set = <K extends keyof S>(k: K, patch: Partial<S[K]>) => setD((cur) => ({ ...cur, [k]: { ...cur[k], ...patch } }));
  const u = d.report.units;
  const f = unitFactor(u);
  const dec = u === "in" ? 2 : 0;
  const toU = (m: number) => Number((m * f).toFixed(dec + 1));
  const dirty = JSON.stringify(d) !== JSON.stringify(value);

  const lengthInput = (label: string, m: number, onM: (m: number) => void, description?: string) => (
    <NumberInput label={label} description={description} suffix={` ${u}`} value={toU(m)} min={0} decimalScale={dec + 1}
      onChange={(v) => onM(num(v, m * f) / f)} />
  );

  const su = sceneUnit(u);
  const sceneInput = (label: string, m: number, onM: (m: number) => void, description?: string) => (
    <NumberInput label={label} description={description} suffix={` ${su.unit}`} value={Number((m * su.factor).toFixed(2))}
      min={0.1} decimalScale={2} onChange={(v) => onM(num(v, m * su.factor) / su.factor)} />
  );

  const submit = (e: FormEvent) => {
    e.preventDefault();
    onSave(d);
  };

  return (
    <form onSubmit={submit} className="settings-form">
      <Group title="Scale">
        <Select label="Scale object" data={SCALE_KINDS} value={d.scale.kind} allowDeselect={false}
          onChange={(v) => v && set("scale", { kind: v as S["scale"]["kind"] })} />
        <Checkbox label="Use a default scale when no scale object is found" checked={d.scale.use_default}
          onChange={(e) => set("scale", { use_default: e.currentTarget.checked })} />
        {d.scale.use_default ? (
          <>
            {sceneInput("Default scale: scene width along the top edge", d.scale.default_top_width_m,
              (m) => set("scale", { default_top_width_m: m }))}
            {sceneInput("Default scale: scene width along the bottom edge", d.scale.default_bottom_width_m,
              (m) => set("scale", { default_bottom_width_m: m }),
              "The scale changes evenly from the top edge (far) to the bottom edge (near).")}
          </>
        ) : null}
        {d.scale.kind === "sphere" ? (
          <>
            {lengthInput("Ball diameter", d.scale.sphere_diameter_m, (m) => set("scale", { sphere_diameter_m: m }))}
            <Select label="Ball colour" data={BALL_COLOURS} value={d.scale.sphere_color} allowDeselect={false}
              onChange={(v) => v && set("scale", { sphere_color: v as S["scale"]["sphere_color"] })} />
          </>
        ) : null}
        {d.scale.kind === "line" ? (
          <NumberInput label="Usual reference length" suffix=" m" decimalScale={3} min={0.01} value={d.scale.line_length_m}
            onChange={(v) => set("scale", { line_length_m: num(v, d.scale.line_length_m) })} />
        ) : null}
        {d.scale.kind === "aruco" ? (
          <>
            {lengthInput("Marker side", d.scale.aruco_marker_m, (m) => set("scale", { aruco_marker_m: m }))}
            <TextInput label="Marker dictionary" value={d.scale.aruco_dictionary}
              onChange={(e) => set("scale", { aruco_dictionary: e.currentTarget.value })} />
          </>
        ) : null}
        <Select label="How the scale changes across the photo" data={SCALE_MODELS} value={d.scale.model} allowDeselect={false}
          onChange={(v) => v && set("scale", { model: v as S["scale"]["model"] })} />
      </Group>

      <Group title="Fragment detection">
        <Select label="Engine" allowDeselect={false} value={d.segmentation.engine}
          data={engineOptions(engines)}
          onChange={(v) => v && set("segmentation", { engine: v })}
          description={engineNote(engines?.find((e) => e.name === d.segmentation.engine))} />
        <NumberInput label="Smallest fragment" suffix=" px" min={4} max={200} value={d.segmentation.min_fragment_px}
          description="Fragments narrower than this many pixels count as fines."
          onChange={(v) => set("segmentation", { min_fragment_px: Math.round(num(v, d.segmentation.min_fragment_px)) })} />
      </Group>

      <Group title="Size curve">
        <Select label="Fragment size" data={SIZE_METRICS} value={d.psd.size_metric} allowDeselect={false}
          onChange={(v) => v && set("psd", { size_metric: v as S["psd"]["size_metric"] })} />
        <Select label="Mass weighting" data={WEIGHTING} value={d.psd.weighting} allowDeselect={false}
          onChange={(v) => v && set("psd", { weighting: v as S["psd"]["weighting"] })} />
        <Select label="Fines finer than the smallest visible fragment" data={FINES} value={d.psd.fines} allowDeselect={false}
          onChange={(v) => v && set("psd", { fines: v as S["psd"]["fines"] })} />
        {d.psd.fines === "manual" ? (
          <NumberInput label="Fines fraction" suffix=" %" min={0} max={100} decimalScale={1}
            value={d.psd.manual_fines != null ? d.psd.manual_fines * 100 : ""}
            onChange={(v) => set("psd", { manual_fines: num(v, 0) / 100 })} />
        ) : null}
      </Group>

      <Group title="Distribution models">
        <Checkbox.Group label="Models to fit" value={d.fit.models}
          onChange={(v) => {
            if (!v.length) return;
            const keep = d.fit.primary_model === "best" || v.includes(d.fit.primary_model);
            set("fit", { models: v, primary_model: keep ? d.fit.primary_model : "best" });
          }}>
          <div className="checks">
            {(models ?? []).map((m) => (
              <Checkbox key={m.key} value={m.key} label={MODEL_NAMES[m.key] ?? m.name} />
            ))}
          </div>
        </Checkbox.Group>
        <Select label="Primary model" description="Gives the sizes outside the measured range." allowDeselect={false}
          data={[
            { value: "best", label: "Best fit, chosen automatically (recommended)" },
            ...d.fit.models.map((k) => ({ value: k, label: MODEL_NAMES[k] ?? k })),
          ]}
          value={d.fit.primary_model}
          onChange={(v) => v && set("fit", { primary_model: v })} />
        <Select label="Fitting method" data={FIT_METHODS} value={d.fit.method} allowDeselect={false}
          onChange={(v) => v && set("fit", { method: v as S["fit"]["method"] })} />
      </Group>

      <Group title="Reporting">
        <div>
          <div className="field-label">Units</div>
          <SegmentedControl value={u} onChange={(v) => set("report", { units: v as S["report"]["units"] })}
            data={[
              { value: "mm", label: "Millimetres" },
              { value: "in", label: "Inches" },
            ]} />
        </div>
        {lengthInput("Fines: finer than", d.report.fines_m, (m) => set("report", { fines_m: m }))}
      </Group>

      <Group title="Merging photos">
        <Select label="Merge" data={MERGE} value={d.merge.mode} allowDeselect={false}
          onChange={(v) => v && set("merge", { mode: v as S["merge"]["mode"] })} />
        <NumberInput label="Range shown around the curve" suffix=" %" min={50} max={99} value={Math.round(d.merge.level * 100)}
          onChange={(v) => set("merge", { level: num(v, d.merge.level * 100) / 100 })} />
        <NumberInput label="Bootstrap resamples" min={0} max={5000} step={100} value={d.merge.n_boot}
          onChange={(v) => set("merge", { n_boot: Math.round(num(v, d.merge.n_boot)) })} />
      </Group>

      <div className="form-actions">
        <Button type="submit" disabled={!dirty} loading={saving}>
          Save settings
        </Button>
        <Button variant="default" disabled={!dirty} onClick={() => setD(value)}>
          Discard changes
        </Button>
        {extraActions}
      </div>
    </form>
  );
}

export function Root() {
  useJobEvents();
  return <Outlet />;
}

export function Problem({ title, text }: { title: string; text: string }) {
  return (
    <Frame>
      <main className="page">
        <h1 className="display">{title}</h1>
        <p className="muted">{text}</p>
        <Button component={Link} to="/" variant="default">
          Go to the projects list
        </Button>
      </main>
    </Frame>
  );
}

export function RouteError() {
  const err = useRouteError();
  if (isRouteErrorResponse(err) && err.status === 404) {
    return <Problem title="Page not found" text="This address does not match any page." />;
  }
  return <Problem title="Something went wrong" text={err instanceof Error ? err.message : String(err)} />;
}
