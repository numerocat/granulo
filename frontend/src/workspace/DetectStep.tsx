import { Button, Progress, Select } from "@mantine/core";
import { useEffect, useState } from "react";
import { Link } from "react-router";
import {
  type Analysis,
  type Engine,
  type Job,
  urls,
  useAnalyses,
  useCancelJob,
  useEngines,
  useJob,
  useStartAnalysis,
  useUpdateImage,
} from "../api";
import { engineNote, engineOptions, notifyError, plural, seconds } from "../lib";
import { PhotoStage } from "./Stage";
import { baseOf, editChain, kAtFn, latestRevision, runSeconds, type StepProps, useSkip } from "./tools";

/** The current time, refreshed every `ms` while mounted. */
function useNow(ms: number): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const t = window.setInterval(() => setNow(Date.now()), ms);
    return () => window.clearInterval(t);
  }, [ms]);
  return now;
}

export function JobProgress({ job, onCancel, cancelling }: { job: Job; onCancel: () => void; cancelling: boolean }) {
  const now = useNow(1000);
  const value = Math.round(job.progress * 100);
  const running = job.status === "running";
  const elapsed = running && job.started_at ? (now - new Date(job.started_at).getTime()) / 1000 : null;
  return (
    <div className="job" role="status">
      <div className="row-between">
        <span>{running ? job.message || "Working" : "Waiting for the worker"}</span>
        <span className="num">{value}%</span>
      </div>
      <Progress value={value} animated={running} color="graphite" size="sm" aria-label="Detection progress" />
      <div className="row-between">
        <span className="small muted">
          {elapsed != null ? `Running for ${seconds(Math.max(elapsed, 0))}` : "Starts when the worker is free"}
        </span>
        <Button variant="subtle" color="brick" size="compact-sm" onClick={onCancel} loading={cancelling}
          disabled={job.cancel_requested}>
          {job.cancel_requested ? "Stopping" : "Cancel"}
        </Button>
      </div>
    </div>
  );
}

function runDetail(a: Analysis): string {
  switch (a.status) {
    case "done": {
      const t = runSeconds(a.timings);
      return `${plural(a.n_fragments, "fragment")}${t != null ? ` in ${seconds(t)}` : ""}`;
    }
    case "failed":
      return `Failed: ${a.error || "unknown error"}`;
    case "cancelled":
      return "Cancelled";
    default:
      return a.status === "queued" ? "Waiting to start" : "Running";
  }
}

export function DetectStep({ image, field, settings, units, view, setView, go }: StepProps) {
  const { data: engines } = useEngines();
  const { data: analyses } = useAnalyses(image.id);
  const start = useStartAnalysis(image.id);
  const cancel = useCancelJob();
  const update = useUpdateImage(image.id);
  const { skip, busy: skipping } = useSkip(image.id, go);
  const [engine, setEngine] = useState(settings.segmentation.engine);
  const active = analyses?.find((a) => a.status === "queued" || a.status === "running");
  const { data: job } = useJob(active?.job);
  const current = analyses?.find((a) => a.id === image.current_analysis_id);
  // hand edits are revisions of a run: the list shows runs, each with the edits it would come back with
  const inUse = baseOf(current, analyses);
  const runs = (analyses ?? [])
    .filter((a) => a.kind !== "edit")
    .map((a) => {
      const show = a.id === inUse && current ? current : latestRevision(a, analyses);
      return { a, show, nEdits: editChain(show, analyses).length };
    });
  const eng: Engine | undefined = engines?.find((e) => e.name === engine);
  const label = (name: string) => engines?.find((e) => e.name === name)?.label ?? name;

  const run = () =>
    start.mutate({ segmentation: { engine } }, { onError: (e) => notifyError(e, "Could not start the detection") });

  return (
    <div className="ws-body">
      <PhotoStage width={image.width} height={image.height} photo={urls.preview(image.id)}
        overlay={current?.status === "done" ? urls.overlay(current.id) : null} overlayOpacity={0.9} view={view}
        onView={setView} pan units={units} kAt={kAtFn(field)} />

      <aside className="side">
        <div>
          <h2 className="h2">Detect fragments</h2>
          <p className="muted">The engine outlines every rock fragment inside the analysis area.</p>
        </div>

        <div className="stack">
          <Select label="Engine" allowDeselect={false} value={engine} onChange={(v) => v && setEngine(v)}
            data={engineOptions(engines)} />
          {eng ? <p className="small muted">{engineNote(eng)}</p> : null}
          {!field?.ok ? (
            <p className="small" style={{ color: "var(--warn)" }}>
              Set the scale before detecting. <Link to="?step=scale">Go to the scale step</Link>
            </p>
          ) : null}
          <Button onClick={run} loading={start.isPending} disabled={!field?.ok || !!active || !eng?.available}>
            Detect fragments
          </Button>
        </div>

        {active && job ? (
          <JobProgress job={job} cancelling={cancel.isPending}
            onCancel={() => cancel.mutate(job.id, { onError: (e) => notifyError(e, "Could not cancel") })} />
        ) : null}

        {runs.length ? (
          <section>
            <h3 className="h3">Detection runs</h3>
            <ul className="list">
              {runs.map(({ a, show, nEdits }) => (
                <li key={a.id}>
                  <div style={{ flex: 1, minWidth: 0 }}>
                    <div>
                      Run {a.revision}, {label(a.engine)}
                      {a.kind === "measure" ? ", measured again" : ""}
                    </div>
                    <div className="small muted" style={a.status === "failed" ? { color: "var(--bad)" } : undefined}>
                      {runDetail(a)}
                      {nEdits ? `, then ${plural(nEdits, "hand edit")}` : ""}
                    </div>
                  </div>
                  {a.id === inUse ? (
                    <span className="badge">In use</span>
                  ) : a.status === "done" ? (
                    <Button size="compact-sm" variant="default" loading={update.isPending}
                      onClick={() => update.mutate({ current_analysis_id: show.id }, { onError: (e) => notifyError(e) })}>
                      Use
                    </Button>
                  ) : null}
                </li>
              ))}
            </ul>
          </section>
        ) : null}

        <div className="side-foot stack">
          {current?.status === "done" ? (
            <Button fullWidth onClick={() => go("review")}>
              Next: review the outlines
            </Button>
          ) : null}
          <Button fullWidth variant="subtle" color="graphite" loading={skipping}
            onClick={() => skip({ scale: true, area: true, detect: true }, "review")}>
            {current?.status === "done" || active ? "Skip this step" : "Skip this step (detect with the default engine)"}
          </Button>
        </div>
      </aside>
    </div>
  );
}
