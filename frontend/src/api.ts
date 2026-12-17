import { type QueryClient, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import createClient from "openapi-fetch";
import type { Readable } from "openapi-typescript-helpers";
import { useEffect } from "react";
import type { components, paths } from "./schema";

export type Schemas = components["schemas"];
/** A response type as openapi-fetch returns it (tuples become plain arrays). */
type Out<K extends keyof Schemas> = Readable<Schemas[K]>;

export type Project = Out<"ProjectOut">;
export type ProjectIn = Schemas["ProjectIn"];
export type ProjectPatch = Schemas["ProjectPatch"];
export type ImageRec = Out<"ImageOut">;
export type Job = Out<"JobOut">;
export type Analysis = Out<"AnalysisOut">;
export type ScaleRef = Out<"ScaleRefOut">;
export type ScaleField = Out<"ScaleFieldOut">;
export type Results = Out<"ResultsOut">;
export type ProjectResults = Out<"ProjectResultsOut">;
export type Fit = Out<"FitOut">;
export type Engine = Out<"EngineOut">;
export type DistributionModel = Out<"DistributionModelOut">;
export type Fragment = Out<"FragmentRow">;
export type Fragments = Out<"FragmentsOut">;
export type Roi = Schemas["RoiIn"];
export type AreaSuggestion = Out<"AreaSuggestion">;
export type SettingsInfo = Out<"SettingsOut">;
export type UploadResult = Out<"UploadOut">;
export type SieveRef = Out<"SieveRefOut">;
export type SensorRecord = Out<"SensorRecordOut">;
export type SensorAdapter = Out<"SensorAdapterOut">;
export type ImportResult = Out<"ImportOut">;
export type Trends = Out<"TrendsOut">;
export type TrendRow = Out<"TrendRow">;

export const api = createClient<paths>({ baseUrl: "" });

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

/** The human-readable part of a FastAPI error body. */
export function detailMessage(body: unknown): string {
  if (body && typeof body === "object" && "detail" in body) {
    const d = (body as { detail: unknown }).detail;
    if (typeof d === "string") return d;
    if (Array.isArray(d)) {
      return d
        .map((e) => {
          const loc = Array.isArray(e?.loc) ? e.loc.filter((x: unknown) => x !== "body").join(".") : "";
          return loc ? `${loc}: ${e?.msg}` : String(e?.msg ?? e);
        })
        .join("; ");
    }
  }
  return "";
}

type FetchResult<T> = { data?: T; error?: unknown; response: Response };

/** Resolve an openapi-fetch call to its data, or throw an ApiError with the server's message. */
export async function unwrap<T>(call: Promise<FetchResult<T>>): Promise<T> {
  const { data, error, response } = await call;
  if (!response.ok) {
    throw new ApiError(response.status, detailMessage(error) || `${response.status} ${response.statusText}`);
  }
  return data as T;
}

/** The browser's time zone, so exports show local times. */
const tz = () => `utc_offset_min=${-new Date().getTimezoneOffset()}`;

export type ExportTable = "curve" | "photos" | "fragments" | "records";

export const urls = {
  report: (projectId: number) => `/api/v1/projects/${projectId}/report?${tz()}`,
  exportXlsx: (projectId: number) => `/api/v1/projects/${projectId}/export.xlsx?${tz()}`,
  exportCsv: (projectId: number, table: ExportTable) => `/api/v1/projects/${projectId}/export/${table}.csv?${tz()}`,
  exportJson: (projectId: number) => `/api/v1/projects/${projectId}/export.json`,
  preview: (imageId: number) => `/api/v1/images/${imageId}/preview`,
  thumb: (imageId: number) => `/api/v1/images/${imageId}/thumb`,
  original: (imageId: number) => `/api/v1/images/${imageId}/original`,
  overlay: (analysisId: number) => `/api/v1/analyses/${analysisId}/overlay.png`,
  labels: (analysisId: number) => `/api/v1/analyses/${analysisId}/labels.png`,
  events: "/api/v1/jobs/events",
};

/** Effective analysis settings as the API returns them (mirrors granulo/settings.py). */
export interface AnalysisSettings {
  scale: {
    kind: "sphere" | "line" | "aruco";
    sphere_diameter_m: number;
    sphere_color: "magenta" | "blue" | "orange" | "red" | "yellow" | "green";
    line_length_m: number;
    aruco_marker_m: number;
    aruco_dictionary: string;
    model: "auto" | "constant" | "rows" | "affine";
    /** Default scale for photos with no scale object: scene widths along the top and bottom edges (m). */
    use_default: boolean;
    default_top_width_m: number;
    default_bottom_width_m: number;
  };
  segmentation: { engine: string; params: Record<string, unknown>; max_side: number; min_fragment_px: number };
  area: { far_field_ratio: number | null };
  psd: {
    size_metric: "minor" | "ecd" | "feret_min" | "feret_max" | "major";
    weighting: "area" | "volume";
    fines: "local_delesse" | "resolved" | "model" | "manual";
    manual_fines: number | null;
    w_max: number;
    min_cells: number;
  };
  fit: { models: string[]; primary_model: string; method: "lsq" | "mle"; fixed: Record<string, Record<string, number>> };
  report: { fines_m: number; units: "mm" | "in" };
  merge: { mode: "pooled" | "equal" | "weighted"; weight_sensor: string | null; n_boot: number; level: number };
}

export const asSettings = (s: Record<string, unknown> | undefined | null) => s as unknown as AnalysisSettings | undefined;

/** Deep partial for override layers sent to the API. */
export type Overrides = { [K in keyof AnalysisSettings]?: Partial<AnalysisSettings[K]> };

export const qk = {
  projects: ["projects"] as const,
  project: (id: number) => ["project", id] as const,
  projectImages: (id: number) => ["project", id, "images"] as const,
  projectResults: (id: number) => ["project", id, "results"] as const,
  image: (id: number) => ["image", id] as const,
  refs: (id: number) => ["image", id, "refs"] as const,
  field: (id: number) => ["image", id, "field"] as const,
  analyses: (id: number) => ["image", id, "analyses"] as const,
  analysis: (id: number) => ["analysis", id] as const,
  fragments: (id: number) => ["analysis", id, "fragments"] as const,
  photoResults: (id: number) => ["analysis", id, "results"] as const,
  job: (id: number) => ["job", id] as const,
  engines: ["engines"] as const,
  models: ["models"] as const,
  settings: ["settings"] as const,
  records: (projectId: number) => ["project", projectId, "records"] as const,
  adapters: ["adapters"] as const,
  trends: ["trends"] as const,
};

// --- registries -------------------------------------------------------------------------
export const useEngines = () =>
  useQuery({ queryKey: qk.engines, queryFn: () => unwrap(api.GET("/api/v1/engines")), staleTime: 60_000 });

export const useModels = () =>
  useQuery({
    queryKey: qk.models,
    queryFn: () => unwrap(api.GET("/api/v1/distribution-models")),
    staleTime: Infinity,
  });

export const useSiteSettings = () =>
  useQuery({ queryKey: qk.settings, queryFn: () => unwrap(api.GET("/api/v1/settings")), staleTime: 30_000 });

export function useSaveSiteSettings() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (s: object) => unwrap(api.PUT("/api/v1/settings", { body: s as Record<string, unknown> })),
    onSuccess: (out) => {
      qc.setQueryData(qk.settings, out);
      qc.invalidateQueries({ queryKey: ["project"] });
      qc.invalidateQueries({ queryKey: ["analysis"] });
      qc.invalidateQueries({ queryKey: qk.trends });
    },
  });
}

// --- projects ---------------------------------------------------------------------------------
export const useProjects = () =>
  useQuery({ queryKey: qk.projects, queryFn: () => unwrap(api.GET("/api/v1/projects")) });

export const useProject = (id: number) =>
  useQuery({
    queryKey: qk.project(id),
    queryFn: () => unwrap(api.GET("/api/v1/projects/{project_id}", { params: { path: { project_id: id } } })),
  });

export function useCreateProject() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: ProjectIn) => unwrap(api.POST("/api/v1/projects", { body })),
    onSuccess: () => qc.invalidateQueries({ queryKey: qk.projects }),
  });
}

export function useUpdateProject(id: number) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: ProjectPatch) =>
      unwrap(api.PATCH("/api/v1/projects/{project_id}", { params: { path: { project_id: id } }, body })),
    onSuccess: (b: Project) => {
      qc.setQueryData(qk.project(id), b);
      qc.invalidateQueries({ queryKey: qk.projects });
      qc.invalidateQueries({ queryKey: qk.projectResults(id) });
      qc.invalidateQueries({ queryKey: ["analysis"] }); // photo results follow project settings
      qc.invalidateQueries({ queryKey: qk.trends });
    },
  });
}

export function useDeleteProject() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (id: number) => unwrap(api.DELETE("/api/v1/projects/{project_id}", { params: { path: { project_id: id } } })),
    onSuccess: () => qc.invalidateQueries({ queryKey: qk.projects }),
  });
}

export const useProjectResults = (id: number, enabled = true) =>
  useQuery({
    queryKey: qk.projectResults(id),
    queryFn: () => unwrap(api.GET("/api/v1/projects/{project_id}/results", { params: { path: { project_id: id } } })),
    enabled,
    placeholderData: (prev) => prev, // keep the previous chart while recomputing
  });

export function useAnalyseProject(id: number) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (args: { force?: boolean; settings?: Record<string, unknown> }) =>
      unwrap(
        api.POST("/api/v1/projects/{project_id}/analyze", {
          params: { path: { project_id: id }, query: { force: args.force ?? false } },
          body: { settings: args.settings ?? {} },
        }),
      ),
    onSuccess: (out) => {
      for (const a of out.queued) if (a.job) qc.setQueryData(qk.job(a.job.id), a.job);
      qc.invalidateQueries({ queryKey: qk.projectImages(id) });
    },
  });
}

// --- sensor data ----------------------------------------------------------------------------
export const useSensorRecords = (projectId: number) =>
  useQuery({
    queryKey: qk.records(projectId),
    queryFn: () =>
      unwrap(api.GET("/api/v1/projects/{project_id}/sensor-records", { params: { path: { project_id: projectId } } })),
  });

export const useSensorAdapters = () =>
  useQuery({ queryKey: qk.adapters, queryFn: () => unwrap(api.GET("/api/v1/sensor-adapters")), staleTime: Infinity });

/** After an import or a deleted record: what an import can change (weights, sieving, summaries). */
function afterSensorChange(qc: QueryClient) {
  qc.invalidateQueries({ queryKey: ["project"] });
  qc.invalidateQueries({ queryKey: qk.projects });
  qc.invalidateQueries({ queryKey: ["image"] });
  qc.invalidateQueries({ queryKey: ["analysis"] });
  qc.invalidateQueries({ queryKey: qk.trends });
}

export function useImportSensorFile(projectId: number) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: async (file: File): Promise<ImportResult> => {
      const form = new FormData();
      form.append("file", file, file.name);
      form.append("project_id", String(projectId));
      // spreadsheet times carry no zone: read them in this computer's zone
      form.append("utc_offset_min", String(-new Date().getTimezoneOffset()));
      const r = await fetch("/api/v1/sensor-records/import", { method: "POST", body: form });
      const body = await r.json().catch(() => ({}));
      if (!r.ok) throw new ApiError(r.status, detailMessage(body) || `Import failed (${r.status})`);
      return body as ImportResult;
    },
    onSuccess: () => afterSensorChange(qc),
  });
}

export function useDeleteSensorRecord() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (id: number) =>
      unwrap(api.DELETE("/api/v1/sensor-records/{record_id}", { params: { path: { record_id: id } } })),
    onSuccess: () => afterSensorChange(qc),
  });
}

export const useTrends = () =>
  useQuery({ queryKey: qk.trends, queryFn: () => unwrap(api.GET("/api/v1/trends")) });

// --- images ---------------------------------------------------------------------------------
export const useProjectImages = (projectId: number) =>
  useQuery({
    queryKey: qk.projectImages(projectId),
    queryFn: () =>
      unwrap(api.GET("/api/v1/projects/{project_id}/images", { params: { path: { project_id: projectId } } })),
  });

export const useImage = (id: number) =>
  useQuery({
    queryKey: qk.image(id),
    queryFn: () => unwrap(api.GET("/api/v1/images/{image_id}", { params: { path: { image_id: id } } })),
  });

/**
 * Uploads photos. Each new photo gets the default scale and area (the server's defaults); with `analyze`
 * the detection starts too.
 */
export function useUpload(projectId: number) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: async ({ files, analyze = false }: { files: File[]; analyze?: boolean }): Promise<UploadResult> => {
      const form = new FormData();
      for (const f of files) form.append("files", f, f.name);
      const q = analyze ? "?analyze=true" : "";
      const r = await fetch(`/api/v1/projects/${projectId}/images${q}`, { method: "POST", body: form });
      const body = await r.json().catch(() => ({}));
      if (!r.ok) throw new ApiError(r.status, detailMessage(body) || `Upload failed (${r.status})`);
      return body as UploadResult;
    },
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: qk.projectImages(projectId) });
      qc.invalidateQueries({ queryKey: qk.project(projectId), exact: true });
      qc.invalidateQueries({ queryKey: qk.projects });
    },
  });
}

/**
 * Use the defaults for steps of a photo (what "Skip" does): the scale objects found or the default scale, the
 * whole photo less what is found to leave out, detection with the default engine.
 */
export function useApplyDefaults(imageId: number) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (steps: Partial<Schemas["DefaultsIn"]>) =>
      unwrap(
        api.POST("/api/v1/images/{image_id}/defaults", {
          params: { path: { image_id: imageId } },
          body: { scale: false, area: false, detect: false, replace: false, ...steps },
        }),
      ),
    onSuccess: (out) => {
      qc.setQueryData(qk.image(imageId), out.image);
      if (out.job) qc.setQueryData(qk.job(out.job.id), out.job);
      invalidateScale(qc, imageId);
      qc.invalidateQueries({ queryKey: qk.analyses(imageId) });
      qc.invalidateQueries({ queryKey: ["project"] });
    },
  });
}

export function useUpdateImage(id: number) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: Schemas["ImagePatch"]) =>
      unwrap(api.PATCH("/api/v1/images/{image_id}", { params: { path: { image_id: id } }, body })),
    onSuccess: (im: ImageRec) => {
      qc.setQueryData(qk.image(id), im);
      qc.invalidateQueries({ queryKey: qk.projectImages(im.project_id) });
      qc.invalidateQueries({ queryKey: qk.projectResults(im.project_id) });
    },
  });
}

export function useDeleteImage() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (im: ImageRec) =>
      unwrap(api.DELETE("/api/v1/images/{image_id}", { params: { path: { image_id: im.id } } })),
    onSuccess: (_d, im) => {
      qc.invalidateQueries({ queryKey: ["project", im.project_id] });
      qc.invalidateQueries({ queryKey: qk.projects });
    },
  });
}

export function useAreaSuggestions(imageId: number) {
  return useMutation({
    mutationFn: (): Promise<AreaSuggestion[]> =>
      unwrap(api.POST("/api/v1/images/{image_id}/area-suggestions", { params: { path: { image_id: imageId } } })),
  });
}

export function useSaveRoi(imageId: number) {
  const update = useUpdateImage(imageId);
  return {
    ...update,
    save: (roi: Roi) => update.mutateAsync({ roi }),
  };
}

// --- scale ------------------------------------------------------------------------------------
export const useScaleRefs = (imageId: number) =>
  useQuery({
    queryKey: qk.refs(imageId),
    queryFn: () =>
      unwrap(api.GET("/api/v1/images/{image_id}/scale-refs", { params: { path: { image_id: imageId } } })),
  });

export const useScaleField = (imageId: number) =>
  useQuery({
    queryKey: qk.field(imageId),
    queryFn: () =>
      unwrap(api.GET("/api/v1/images/{image_id}/scale-field", { params: { path: { image_id: imageId } } })),
    placeholderData: (prev) => prev,
  });

function invalidateScale(qc: QueryClient, imageId: number) {
  qc.invalidateQueries({ queryKey: qk.refs(imageId) });
  qc.invalidateQueries({ queryKey: qk.field(imageId) });
  qc.invalidateQueries({ queryKey: qk.image(imageId), exact: true });
  qc.invalidateQueries({ queryKey: ["project"] });
}

export function useAddRef(imageId: number) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: Schemas["SphereRefIn"] | Schemas["LineRefIn"] | Schemas["ManualRefIn"] | Schemas["ArucoRefIn"]) =>
      unwrap(api.POST("/api/v1/images/{image_id}/scale-refs", { params: { path: { image_id: imageId } }, body })),
    onSuccess: () => invalidateScale(qc, imageId),
  });
}

/** Change the real diameter of a placed ball, or of every ball of the photo. */
export function useBallSize(imageId: number) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ id, ...body }: Schemas["BallSizeIn"] & { id: number }) =>
      unwrap(api.PATCH("/api/v1/scale-refs/{ref_id}", { params: { path: { ref_id: id } }, body })),
    onSuccess: () => invalidateScale(qc, imageId),
  });
}

export function useDeleteRef(imageId: number) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (refId: number) =>
      unwrap(api.DELETE("/api/v1/scale-refs/{ref_id}", { params: { path: { ref_id: refId } } })),
    onSuccess: () => invalidateScale(qc, imageId),
  });
}

/** Set the scale by hand from the scene widths along the top and bottom edges (replaces every reference). */
export function useScaleByHand(imageId: number) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: Schemas["ScaleByHandIn"]) =>
      unwrap(
        api.POST("/api/v1/images/{image_id}/scale-refs/scene-widths", { params: { path: { image_id: imageId } }, body }),
      ),
    onSuccess: (f) => {
      qc.setQueryData(qk.field(imageId), f);
      invalidateScale(qc, imageId);
    },
  });
}

export function useDetectRefs(imageId: number) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: Schemas["DetectIn"]) =>
      unwrap(api.POST("/api/v1/images/{image_id}/scale-refs/detect", { params: { path: { image_id: imageId } }, body })),
    onSuccess: () => invalidateScale(qc, imageId),
  });
}

// --- analyses & jobs ----------------------------------------------------------------------
export const useAnalyses = (imageId: number) =>
  useQuery({
    queryKey: qk.analyses(imageId),
    queryFn: () =>
      unwrap(api.GET("/api/v1/images/{image_id}/analyses", { params: { path: { image_id: imageId } } })),
  });

export const useAnalysis = (id: number | null | undefined) =>
  useQuery({
    queryKey: qk.analysis(id ?? 0),
    queryFn: () => unwrap(api.GET("/api/v1/analyses/{analysis_id}", { params: { path: { analysis_id: id! } } })),
    enabled: !!id,
  });

export const useFragments = (id: number | null | undefined) =>
  useQuery({
    queryKey: qk.fragments(id ?? 0),
    queryFn: () =>
      unwrap(api.GET("/api/v1/analyses/{analysis_id}/fragments", { params: { path: { analysis_id: id! } } })),
    enabled: !!id,
    staleTime: Infinity,
  });

export const usePhotoResults = (id: number | null | undefined) =>
  useQuery({
    queryKey: qk.photoResults(id ?? 0),
    queryFn: () =>
      unwrap(api.GET("/api/v1/analyses/{analysis_id}/results", { params: { path: { analysis_id: id! } } })),
    enabled: !!id,
    placeholderData: (prev) => prev,
  });

export function useStartAnalysis(imageId: number) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (settings: Record<string, unknown>) =>
      unwrap(
        api.POST("/api/v1/images/{image_id}/analyses", {
          params: { path: { image_id: imageId } },
          body: { settings },
        }),
      ),
    onSuccess: (a: Analysis) => {
      if (a.job) qc.setQueryData(qk.job(a.job.id), a.job);
      qc.setQueryData(qk.analysis(a.id), a);
      qc.invalidateQueries({ queryKey: qk.analyses(imageId) });
      qc.invalidateQueries({ queryKey: qk.image(imageId), exact: true });
      qc.invalidateQueries({ queryKey: ["project"] });
    },
  });
}

/** Hand edits: the server measures the edited outlines at once and makes them the photo's current analysis. */
export function useEditAnalysis(imageId: number) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ analysisId, ops }: { analysisId: number; ops: Schemas["EditIn"]["ops"] }) =>
      unwrap(
        api.POST("/api/v1/analyses/{analysis_id}/edits", {
          params: { path: { analysis_id: analysisId } },
          body: { ops },
        }),
      ),
    onSuccess: (a: Analysis) => {
      qc.setQueryData(qk.analysis(a.id), a);
      qc.setQueryData<ImageRec>(qk.image(imageId), (im) => (im ? { ...im, current_analysis_id: a.id } : im));
      qc.invalidateQueries({ queryKey: qk.analyses(imageId) });
      qc.invalidateQueries({ queryKey: qk.image(imageId), exact: true });
      qc.invalidateQueries({ queryKey: ["project"] });
      qc.invalidateQueries({ queryKey: qk.projects });
    },
    onError: (e) => {
      // 409: the outlines changed elsewhere; fetch the photo again so the page shows the ones in use
      if (e instanceof ApiError && e.status === 409) {
        qc.invalidateQueries({ queryKey: qk.image(imageId), exact: true });
        qc.invalidateQueries({ queryKey: qk.analyses(imageId) });
      }
    },
  });
}

export function useCancelJob() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (jobId: number) =>
      unwrap(api.POST("/api/v1/jobs/{job_id}/cancel", { params: { path: { job_id: jobId } } })),
    onSuccess: (job: Job) => applyJob(qc, job),
  });
}

/** Live job state: seeded from the record that mentioned it, then kept fresh by the event stream. */
export const useJob = (job: Job | null | undefined) =>
  useQuery({
    queryKey: qk.job(job?.id ?? 0),
    queryFn: () => unwrap(api.GET("/api/v1/jobs/{job_id}", { params: { path: { job_id: job!.id } } })),
    enabled: !!job,
    initialData: job ?? undefined,
    staleTime: Infinity,
  });

const TERMINAL = new Set(["done", "failed", "cancelled"]);

/** Merge a job update (from the event stream or a mutation) into the cache. */
export function applyJob(qc: QueryClient, job: Job) {
  const prev = qc.getQueryData<Job>(qk.job(job.id));
  qc.setQueryData(qk.job(job.id), job);
  const finished = TERMINAL.has(job.status) && prev?.status !== job.status;
  if (finished || !prev) {
    qc.invalidateQueries({ queryKey: qk.image(job.image_id), exact: true });
    qc.invalidateQueries({ queryKey: qk.analyses(job.image_id) });
    qc.invalidateQueries({ queryKey: qk.analysis(job.analysis_id), exact: true });
  }
  if (finished) {
    qc.invalidateQueries({ queryKey: ["project"] });
    qc.invalidateQueries({ queryKey: qk.projects });
  }
}

/**
 * Live job updates for the whole app: every job change updates the cached queries.
 *
 * The stream is open only while the page is visible. A browser allows six connections to a server, shared by all
 * its tabs, and each open stream holds one: left open in hidden tabs, or in pages the browser keeps for its Back
 * button, they would leave none for anything else and the app would stop loading.
 */
export function useJobEvents() {
  const qc = useQueryClient();
  useEffect(() => {
    let es: EventSource | null = null;
    let first = true;
    const onJob = (e: MessageEvent) => {
      try {
        applyJob(qc, JSON.parse(e.data) as Job);
      } catch {
        /* a malformed event is skipped; the next one carries the full state */
      }
    };
    const close = () => {
      es?.close();
      es = null;
    };
    const open = () => {
      if (es) return;
      es = new EventSource(urls.events);
      es.addEventListener("job", onJob as EventListener);
      if (!first) void qc.invalidateQueries(); // catch up with what changed while hidden
      first = false;
    };
    const sync = () => (document.visibilityState === "visible" ? open() : close());
    sync();
    document.addEventListener("visibilitychange", sync);
    window.addEventListener("pagehide", close);
    window.addEventListener("pageshow", sync);
    return () => {
      document.removeEventListener("visibilitychange", sync);
      window.removeEventListener("pagehide", close);
      window.removeEventListener("pageshow", sync);
      close();
    };
  }, [qc]);
}
