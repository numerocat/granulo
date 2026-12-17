import { Button, NumberInput, Switch } from "@mantine/core";
import { Link } from "react-router";
import { useAnalysis, usePhotoResults, useUpdateImage } from "../api";
import { FitsTable, LoadError, Loading, MainResults, ResultsChart, Warnings } from "../components";
import { notifyError, pxSize } from "../lib";
import type { StepProps } from "./tools";

export function ResultsStep({ project, image, field, settings, units, go }: StepProps) {
  const { data: a, isLoading: finding } = useAnalysis(image.current_analysis_id);
  const done = a?.status === "done" ? a : null;
  const { data: res, error, isLoading } = usePhotoResults(done?.id);
  const update = useUpdateImage(image.id);

  return (
    <div className="ws-body">
      <div className="results-main">
        {finding ? (
          <Loading label="Loading the results" />
        ) : !done ? (
          <div className="panel pad">
            <h2 className="h2">No results yet</h2>
            <p className="muted">Detect the fragments in this photo first.</p>
            <Button onClick={() => go("detect")}>Go to detection</Button>
          </div>
        ) : isLoading ? (
          <Loading label="Computing the size curve" />
        ) : error ? (
          <LoadError error={error} />
        ) : res ? (
          <>
            <div className="panel pad">
              <MainResults results={res} settings={settings} units={units} />
            </div>
            <section className="panel pad">
              <h2 className="h2">Grading curve</h2>
              <ResultsChart results={res} units={units} settings={settings} title={`Grading curve of ${image.filename}`} />
              <Warnings items={[...res.warnings, ...res.curve.warnings]} />
            </section>
            <section className="panel pad">
              <h2 className="h2">Fitted models</h2>
              <FitsTable results={res} units={units} />
              <p className="small muted" style={{ marginBottom: 0 }}>
                Choose the models and the primary model for all the photos on the{" "}
                <Link to={`/projects/${project.id}?tab=results`}>results tab</Link>.
              </p>
            </section>
          </>
        ) : null}
      </div>

      <aside className="side">
        <div>
          <h2 className="h2">This photo</h2>
          <p className="muted">{image.filename}</p>
        </div>
        {field?.ok ? (
          <dl className="kv">
            <dt>Nearest part</dt>
            <dd>{pxSize(field.k_max, units)}</dd>
            <dt>Farthest part</dt>
            <dd>{pxSize(field.k_min, units)}</dd>
          </dl>
        ) : null}
        <div className="stack">
          <Switch label="Include in the merged results" checked={image.include_in_project}
            onChange={(e) => update.mutate({ include_in_project: e.currentTarget.checked }, { onError: (err) => notifyError(err) })} />
          {settings.merge.mode === "weighted" ? (
            <NumberInput label="Weight when merging" description="For example the tonnage this photo represents."
              min={0} value={image.weight ?? ""}
              onBlur={(e) => {
                const v = Number.parseFloat(e.currentTarget.value);
                update.mutate({ weight: Number.isFinite(v) ? v : null }, { onError: (err) => notifyError(err) });
              }} />
          ) : null}
        </div>
        <div className="side-foot">
          <Button component={Link} to={`/projects/${project.id}?tab=results`} variant="default" fullWidth>
            Merged results
          </Button>
        </div>
      </aside>
    </div>
  );
}
