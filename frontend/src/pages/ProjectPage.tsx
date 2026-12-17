import {
  ActionIcon,
  Button,
  Checkbox,
  CloseButton,
  FileButton,
  Modal,
  Popover,
  Tabs,
  Textarea,
  TextInput,
} from "@mantine/core";
import { Dropzone, type FileRejection } from "@mantine/dropzone";
import { IconAlertTriangle, IconPhotoUp, IconTrash, IconUpload } from "@tabler/icons-react";
import { type FormEvent, useState } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router";
import {
  type AnalysisSettings,
  asSettings,
  type ImageRec,
  type ImportResult,
  type Project,
  type ProjectResults,
  urls,
  useAnalyseProject,
  useAnalysis,
  useDeleteProject,
  useDeleteSensorRecord,
  useImportSensorFile,
  useProject,
  useProjectImages,
  useProjectResults,
  useSensorRecords,
  useSiteSettings,
  useUpdateProject,
  useUpload,
} from "../api";
import {
  Empty,
  FitsTable,
  Frame,
  LoadError,
  Loading,
  MainResults,
  PhotoStatus,
  ProjectExports,
  ResultsChart,
  SettingsForm,
  Warnings,
} from "../components";
import {
  anyEstimated,
  dateTime,
  deepMerge,
  diff,
  localInputValue,
  MODEL_NAMES,
  notifyDone,
  notifyError,
  pct,
  plural,
  recordSummary,
  sizeNumber,
  type Units,
  useEffectiveSettings,
} from "../lib";
import { useTouch } from "../workspace/tools";

export function ProjectPage() {
  const projectId = Number(useParams().projectId);
  const [params, setParams] = useSearchParams();
  const tab = params.get("tab") ?? "photos";
  const { data: project, error } = useProject(projectId);
  const { data: images } = useProjectImages(projectId);
  const settings = useEffectiveSettings(project);
  const nDone = images?.filter((i) => i.current_analysis_id != null && i.include_in_project).length ?? 0;
  const { data: res } = useProjectResults(projectId, nDone > 0);
  const units = settings?.report.units ?? "mm";

  if (error || !project || !settings) {
    return (
      <Frame crumbs={[{ label: "Projects", to: "/" }, { label: "Project" }]}>
        <main className="page">{error ? <LoadError error={error} /> : <Loading />}</main>
      </Frame>
    );
  }

  const results = nDone > 0 ? res : undefined;
  const r = results?.results;
  const meta = [project.dated_at ? dateTime(project.dated_at) : "", project.location].filter(Boolean);

  return (
    <Frame crumbs={[{ label: "Projects", to: "/" }, { label: project.name }]}>
      <main className="page">
        <header className="project-head">
          <div>
            <h1 className="display">{project.name}</h1>
            {meta.length ? (
              <p className="meta muted">
                {meta.map((m) => (
                  <span key={m}>{m}</span>
                ))}
              </p>
            ) : null}
            <ProjectExports projectId={project.id} ready={!!r} />
          </div>
          {r && tab !== "results" ? (
            <div className="project-sizes">
              <MainResults results={r} settings={settings} units={units} />
              <p className="small muted" style={{ margin: "6px 0 0" }}>
                From {plural(r.n_photos, "photo")}.
                {anyEstimated(r)
                  ? ` Values marked ≈ come from the ${MODEL_NAMES[r.primary] ?? r.primary} fit.`
                  : ""}
              </p>
            </div>
          ) : null}
        </header>

        <Tabs value={tab} onChange={(v) => setParams(!v || v === "photos" ? {} : { tab: v }, { replace: true })}
          keepMounted={false} className="tabs">
          <Tabs.List>
            <Tabs.Tab value="photos">Photos{images ? ` (${images.length})` : ""}</Tabs.Tab>
            <Tabs.Tab value="results">Results</Tabs.Tab>
            <Tabs.Tab value="data">Data</Tabs.Tab>
            <Tabs.Tab value="details">Details</Tabs.Tab>
          </Tabs.List>
          <Tabs.Panel value="photos" pt="lg">
            <PhotosTab project={project} images={images} />
          </Tabs.Panel>
          <Tabs.Panel value="results" pt="lg">
            <ResultsTab project={project} res={results} settings={settings} units={units} />
          </Tabs.Panel>
          <Tabs.Panel value="data" pt="lg">
            <DataTab project={project} />
          </Tabs.Panel>
          <Tabs.Panel value="details" pt="lg">
            <DetailsTab project={project} settings={settings} />
          </Tabs.Panel>
        </Tabs>
      </main>
    </Frame>
  );
}

const ACCEPT = {
  "image/*": [".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp", ".heic", ".heif"],
};

function PhotoTile({ projectId, image }: { projectId: number; image: ImageRec }) {
  const { data: a } = useAnalysis(image.current_analysis_id);
  return (
    <Link to={`/projects/${projectId}/photos/${image.id}`} className={`photo-tile${image.include_in_project ? "" : " excluded"}`}>
      <img src={urls.thumb(image.id)} alt="" loading="lazy" width={360} height={270} />
      <div className="meta">
        <span className="name">{image.filename}</span>
        <PhotoStatus image={image} fragments={a?.status === "done" ? a.n_fragments : null} />
        {!image.include_in_project ? <span className="small muted">Left out of the project results</span> : null}
      </div>
    </Link>
  );
}

export function PhotosTab({ project, images }: { project: Project; images: ImageRec[] | undefined }) {
  const upload = useUpload(project.id);
  const touch = useTouch();
  const analyse = useAnalyseProject(project.id);
  const [auto, setAuto] = useState(() => localStorage.getItem("granulo.upload.analyze") !== "0");
  const busy = (im: ImageRec) => im.status === "queued" || im.status === "running";
  // photos with no scale get the default scale when detected, so every photo not yet analysed is ready
  const ready = images?.filter((im) => !im.current_analysis_id && !busy(im)) ?? [];
  const noScale = images?.filter((im) => !im.n_refs) ?? [];

  const onDrop = async (files: File[]) => {
    try {
      const out = await upload.mutateAsync({ files, analyze: auto });
      if (out.images.length) {
        notifyDone(
          `Added ${plural(out.images.length, "photo")}${auto ? ", detecting the fragments with the defaults" : ""}`,
        );
      }
      for (const e of out.errors) notifyError(e.error, e.filename);
    } catch (err) {
      notifyError(err, "Upload failed");
    }
  };

  const onReject = (rejected: FileRejection[]) => {
    for (const r of rejected) notifyError(r.errors.map((e) => e.message).join("; "), r.file.name);
  };

  const detectAll = async () => {
    try {
      const out = await analyse.mutateAsync({});
      if (out.queued.length) notifyDone(`Detecting fragments in ${plural(out.queued.length, "photo")}`);
      for (const s of out.skipped) notifyError(s.reason, s.filename);
    } catch (err) {
      notifyError(err, "Could not start detection");
    }
  };

  return (
    <div style={{ display: "grid", gap: 20 }}>
      <Dropzone onDrop={onDrop} onReject={onReject} accept={ACCEPT} maxSize={200 * 1024 ** 2} loading={upload.isPending}
        className="drop">
        <div className="drop-inner">
          <IconPhotoUp size={30} stroke={1.5} aria-hidden />
          <div>
            <div className="h3">
              {touch ? "Choose muckpile photos, or take one" : "Drop muckpile photos here, or click to choose them"}
            </div>
            <div className="small muted">
              JPEG, PNG, WebP, TIFF or HEIC, up to 200 MB each. The scale balls in each photo are found automatically;
              a photo without them gets the default scale.
            </div>
          </div>
        </div>
      </Dropzone>
      <Checkbox checked={auto} label="Detect the fragments right after upload, with the default scale, area and engine"
        description="You can still check and change every step of each photo afterwards."
        onChange={(e) => {
          const v = e.currentTarget.checked;
          localStorage.setItem("granulo.upload.analyze", v ? "1" : "0");
          setAuto(v);
        }} />

      {images?.length ? (
        <>
          <div className="row-between">
            <p className="muted" style={{ margin: 0 }}>
              {!noScale.length
                ? `${plural(images.length, "photo")}, all with a scale.`
                : `${noScale.length} of ${images.length} photos have no scale yet: they get the default scale when detected.`}
            </p>
            <Button onClick={detectAll} loading={analyse.isPending} disabled={!ready.length}>
              {ready.length ? `Detect fragments in ${plural(ready.length, "photo")}` : "Detect fragments"}
            </Button>
          </div>
          <div className="photo-grid">
            {images.map((im) => (
              <PhotoTile key={im.id} projectId={project.id} image={im} />
            ))}
          </div>
        </>
      ) : null}
    </div>
  );
}

const MERGE_NOTE: Record<string, string> = {
  pooled: "pooled by measured area",
  equal: "each photo counted the same",
  weighted: "weighted per photo",
};

export function ResultsTab({
  project,
  res,
  settings,
  units,
}: {
  project: Project;
  res: ProjectResults | undefined;
  settings: AnalysisSettings;
  units: Units;
}) {
  const update = useUpdateProject(project.id);
  const r = res?.results;
  if (!res || !r) {
    return (
      <Empty title="No results yet"
        action={
          <Button component={Link} to="?tab=photos" variant="default">
            Go to the photos
          </Button>
        }>
        Results appear here once at least one photo of this project has been analysed.
      </Empty>
    );
  }
  const used = asSettings(res.settings) ?? settings;
  const photos =
    res.photos.length > 1 ? res.photos.map((p) => ({ key: String(p.image_id), label: p.filename, passing: p.passing })) : [];
  const outliers = new Map(r.outliers.filter((o) => o.image_id != null).map((o) => [o.image_id as number, o]));
  const weighted = used.merge.mode === "weighted";

  const onFits = ({ models, primary }: { models: string[]; primary: string }) =>
    update.mutate(
      { settings: deepMerge(project.settings, { fit: { models, primary_model: primary } }) },
      { onError: (e) => notifyError(e, "Could not change the models") },
    );

  return (
    <div className="results-grid">
      <section className="panel pad span-2">
        <MainResults results={r} settings={used} units={units} />
      </section>

      <section className="panel pad span-2">
        <div className="section-head">
          <h2 className="h2">Grading curve</h2>
          <span className="small muted">
            {plural(r.n_photos, "photo")}, {MERGE_NOTE[used.merge.mode] ?? used.merge.mode}
          </span>
        </div>
        <ResultsChart results={r} units={units} settings={used} photos={photos} reference={res.reference}
          title={`Grading curve of project ${project.name}`} />
        <Warnings items={[...res.warnings, ...r.warnings]} />
      </section>

      <section className="panel pad span-2">
        <h2 className="h2">Fitted models</h2>
        <p className="small muted">
          The primary model gives the sizes outside the measured range. Untick a model to stop fitting it.
        </p>
        <FitsTable results={r} units={units} enabled={used.fit.models} primarySetting={used.fit.primary_model}
          onChange={onFits} busy={update.isPending} />
      </section>

      <section className="panel pad span-2">
        <h2 className="h2">Photos</h2>
        <table className="data-table">
          <thead>
            <tr>
              <th>Photo</th>
              <th className="r wide-only">Fragments</th>
              <th className="r">P80 ({units})</th>
              <th className="r">P50 ({units})</th>
              <th className="r wide-only">Mean size ({units})</th>
              <th className="r">Fines</th>
              {weighted ? <th className="r">Weight</th> : null}
            </tr>
          </thead>
          <tbody>
            {res.photos.map((p) => {
              const o = outliers.get(p.image_id);
              return (
                <tr key={p.image_id}>
                  <td>
                    <Link to={`/projects/${project.id}/photos/${p.image_id}?step=results`}>{p.filename}</Link>
                    {o ? (
                      <div className="small flag">
                        <IconAlertTriangle size={14} aria-hidden />
                        P50 differs from the other photos
                      </div>
                    ) : null}
                  </td>
                  <td className="r wide-only">{p.n_fragments.toLocaleString("en-US")}</td>
                  <td className="r">{sizeNumber(p.p80, units)}</td>
                  <td className="r">{sizeNumber(p.p50, units)}</td>
                  <td className="r wide-only">{sizeNumber(p.mean, units)}</td>
                  <td className="r">{pct(p.fines)}</td>
                  {weighted ? <td className="r">{p.weight ?? "-"}</td> : null}
                </tr>
              );
            })}
            {res.skipped.map((s) => (
              <tr key={`skip-${s.image_id}`}>
                <td>
                  <Link to={`/projects/${project.id}/photos/${s.image_id}`}>{s.filename}</Link>
                </td>
                <td colSpan={weighted ? 6 : 5} className="muted small">
                  Not included: {s.reason}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </div>
  );
}

interface LastImport {
  file: string;
  result: ImportResult;
}

/** Files imported for this project (payload tonnes, sieving) and what each one changed. */
export function DataTab({ project }: { project: Project }) {
  const { data: records } = useSensorRecords(project.id);
  const imp = useImportSensorFile(project.id);
  const del = useDeleteSensorRecord();
  const [last, setLast] = useState<LastImport | null>(null);
  const shown = (records ?? []).filter((x) => x.kind !== "photo");
  const nPhotoInfo = (records ?? []).length - shown.length;

  const onFile = (file: File | null) => {
    if (!file) return;
    imp.mutate(file, {
      onSuccess: (result) => {
        setLast({ file: file.name, result });
        notifyDone(`Imported ${file.name}: ${plural(result.applied.length, "row")} used`);
      },
      onError: (e) => notifyError(e, `Could not import ${file.name}`),
    });
  };

  return (
    <section className="panel pad">
      <div className="section-head">
        <h2 className="h2">Imported data</h2>
        <FileButton onChange={onFile} accept=".csv,.tsv,.txt,.json">
          {(props) => (
            <Button {...props} variant="default" size="xs" loading={imp.isPending}
              leftSection={<IconUpload size={15} aria-hidden />}>
              Import a file
            </Button>
          )}
        </FileButton>
      </div>
      <p className="small muted" style={{ marginTop: 0 }}>
        CSV tables from a spreadsheet: a sieving result (size in mm, % passing), drawn on the grading curve, or the
        tonnes each photo stands for (photo, tonnes). JSON records from other
        systems work too. Rows that name another project go to that project.
      </p>
      {last ? <ImportReport last={last} projectId={project.id} onClose={() => setLast(null)} /> : null}
      {shown.length ? (
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>Data</th>
                <th>For</th>
                <th>Content</th>
                <th>Recorded</th>
                <th aria-label="Delete" />
              </tr>
            </thead>
            <tbody>
              {shown.map((x) => (
                <tr key={x.id}>
                  <td>
                    {x.kind_label}
                    <div className="small muted">from {x.source === "api" ? "another system" : `a ${x.source.toUpperCase()} file`}</div>
                  </td>
                  <td>{x.image ?? "The project"}</td>
                  <td className="small">{recordSummary(x.kind, x.payload as Record<string, unknown>)}</td>
                  <td className="small">{x.recorded_at ? dateTime(x.recorded_at) : "-"}</td>
                  <td className="r">
                    <DeleteRecord label={x.kind_label} busy={del.isPending}
                      onDelete={() =>
                        del.mutate(x.id, {
                          onSuccess: () => notifyDone(`Deleted the ${x.kind_label.toLowerCase()} record`),
                          onError: (e) => notifyError(e, "Could not delete the record"),
                        })
                      } />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <p className="small muted">Nothing imported for this project yet.</p>
      )}
      {nPhotoInfo ? (
        <p className="small muted" style={{ marginBottom: 0 }}>
          Camera, time taken and GPS position were read from {plural(nPhotoInfo, "photo")} when uploaded.
        </p>
      ) : null}
    </section>
  );
}

function ImportReport({ last, projectId, onClose }: { last: LastImport; projectId: number; onClose: () => void }) {
  const { result } = last;
  const here = result.applied.filter((a) => a.project_id === projectId);
  const elsewhere = [...new Set(result.applied.filter((a) => a.project_id !== projectId).map((a) => a.project))];
  return (
    <div className="import-report" role="status">
      <div className="row-between">
        <strong>
          {last.file}: {result.applied.length} of {plural(result.records, "row")} used
        </strong>
        <CloseButton size="sm" aria-label="Close the import report" onClick={onClose} />
      </div>
      {here.length ? (
        <ul>
          {here.slice(0, 6).map((a) => (
            <li key={`${a.where}`}>{a.note}</li>
          ))}
          {here.length > 6 ? <li>and {here.length - 6} more</li> : null}
        </ul>
      ) : null}
      {elsewhere.length ? <p>Also applied to {plural(elsewhere.length, "other project")}: {elsewhere.join(", ")}.</p> : null}
      {result.skipped.length ? (
        <>
          <p style={{ color: "var(--warn)" }}>Not used:</p>
          <ul>
            {result.skipped.slice(0, 8).map((s) => (
              <li key={s.where}>
                {s.where}: {s.reason}
              </li>
            ))}
            {result.skipped.length > 8 ? <li>and {result.skipped.length - 8} more</li> : null}
          </ul>
        </>
      ) : null}
    </div>
  );
}

function DeleteRecord({ label, onDelete, busy }: { label: string; onDelete: () => void; busy: boolean }) {
  const [open, setOpen] = useState(false);
  return (
    <Popover opened={open} onChange={setOpen} position="left" withArrow trapFocus>
      <Popover.Target>
        <ActionIcon variant="subtle" color="graphite" aria-label={`Delete the ${label.toLowerCase()} record`}
          onClick={() => setOpen((o) => !o)}>
          <IconTrash size={16} aria-hidden />
        </ActionIcon>
      </Popover.Target>
      <Popover.Dropdown>
        <p className="small" style={{ margin: "0 0 8px", maxWidth: 240 }}>
          Delete this record? A photo's weight it set stays as it is.
        </p>
        <div style={{ display: "flex", gap: 8, justifyContent: "flex-end" }}>
          <Button size="xs" variant="default" onClick={() => setOpen(false)}>
            Keep
          </Button>
          <Button size="xs" color="brick" loading={busy} onClick={() => (setOpen(false), onDelete())}>
            Delete record
          </Button>
        </div>
      </Popover.Dropdown>
    </Popover>
  );
}

export function DetailsTab({ project, settings }: { project: Project; settings: AnalysisSettings }) {
  const update = useUpdateProject(project.id);
  const del = useDeleteProject();
  const navigate = useNavigate();
  const { data: site } = useSiteSettings();
  const [name, setName] = useState(project.name);
  const [when, setWhen] = useState(project.dated_at ? localInputValue(new Date(project.dated_at)) : "");
  const [location, setLocation] = useState(project.location);
  const [notes, setNotes] = useState(project.notes);
  const [confirm, setConfirm] = useState(false);
  const overridden = Object.keys(project.settings ?? {}).length > 0;

  const saveDetails = (e: FormEvent) => {
    e.preventDefault();
    update.mutate(
      { name: name.trim(), dated_at: when ? new Date(when).toISOString() : null, location, notes },
      { onSuccess: () => notifyDone("Project details saved"), onError: (err) => notifyError(err, "Could not save") },
    );
  };

  const saveSettings = (s: AnalysisSettings) => {
    if (!site) return;
    update.mutate(
      { settings: diff(site.effective, s) },
      {
        onSuccess: () => notifyDone("Settings saved for this project"),
        onError: (err) => notifyError(err, "Could not save the settings"),
      },
    );
  };

  const remove = async () => {
    try {
      await del.mutateAsync(project.id);
      navigate("/");
      notifyDone(`Deleted project ${project.name}`);
    } catch (err) {
      notifyError(err, "Could not delete the project");
    }
  };

  return (
    <div className="details-grid">
      <section className="panel pad">
        <h2 className="h2">Details</h2>
        <form onSubmit={saveDetails} style={{ display: "grid", gap: 14, marginTop: 12 }}>
          <TextInput label="Name" required value={name} onChange={(e) => setName(e.currentTarget.value)} />
          <TextInput label="Date" type="datetime-local" value={when} onChange={(e) => setWhen(e.currentTarget.value)} />
          <TextInput label="Location" placeholder="Pit, bench or stockpile" value={location}
            onChange={(e) => setLocation(e.currentTarget.value)} />
          <Textarea label="Notes" autosize minRows={3} value={notes} onChange={(e) => setNotes(e.currentTarget.value)} />
          <div>
            <Button type="submit" loading={update.isPending} disabled={!name.trim()}>
              Save details
            </Button>
          </div>
        </form>
      </section>

      <section className="panel pad">
        <h2 className="h2">Analysis settings for this project</h2>
        <p className="small muted">
          {overridden
            ? "This project changes some of the site settings."
            : "This project uses the site settings. Changes here apply to this project only."}{" "}
          Size curve, model and reporting changes show at once. An engine change applies to the next detection. Ball
          size, ball colour and default scale widths apply to photos added from now on: for a photo that is already
          here, change the scale in its Scale step, then detect again.
        </p>
        <SettingsForm key={JSON.stringify(settings)} value={settings} saving={update.isPending} onSave={saveSettings}
          extraActions={
            overridden ? (
              <Button variant="subtle" color="graphite"
                onClick={() => update.mutate({ settings: {} }, { onSuccess: () => notifyDone("Back to the site settings") })}>
                Use the site settings
              </Button>
            ) : null
          } />
      </section>

      <section className="panel pad">
        <h2 className="h2">Delete project</h2>
        <p className="small muted">Removes the project, its photos and every analysis of them.</p>
        <Button color="brick" variant="outline" onClick={() => setConfirm(true)}>
          Delete project
        </Button>
      </section>

      <Modal opened={confirm} onClose={() => setConfirm(false)} title={<span className="h2">Delete project {project.name}?</span>}>
        <p style={{ marginTop: 0 }}>
          {plural(project.n_images ?? 0, "photo")} and all their analyses will be deleted. This cannot be undone.
        </p>
        <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
          <Button variant="default" onClick={() => setConfirm(false)}>
            Keep project
          </Button>
          <Button color="brick" loading={del.isPending} onClick={remove}>
            Delete project
          </Button>
        </div>
      </Modal>
    </div>
  );
}
