import { ActionIcon, Button, Tooltip } from "@mantine/core";
import { IconCheck, IconChevronLeft, IconChevronRight, IconPlayerTrackNext } from "@tabler/icons-react";
import { type ReactNode, useEffect, useState } from "react";
import { Link, useParams, useSearchParams } from "react-router";
import { type ImageRec, useImage, useProject, useProjectImages, useScaleField } from "../api";
import { Frame, LoadError, Loading } from "../components";
import { useEffectiveSettings } from "../lib";
import { AreaStep } from "./AreaStep";
import { DetectStep } from "./DetectStep";
import { ResultsStep } from "./ResultsStep";
import { ReviewStep } from "./ReviewStep";
import { ScaleStep } from "./ScaleStep";
import type { View } from "./Stage";
import { type StepKey, type StepProps, useSkip } from "./tools";

type StepState = "done" | "default" | undefined;

const STEPS: { key: StepKey; label: string }[] = [
  { key: "scale", label: "Scale" },
  { key: "area", label: "Area" },
  { key: "detect", label: "Detect" },
  { key: "review", label: "Review" },
  { key: "results", label: "Results" },
];

function Pager({ projectId, images, current, step }: { projectId: number; images: ImageRec[]; current: number; step: StepKey }) {
  const i = images.findIndex((im) => im.id === current);
  if (i < 0 || images.length < 2) return null;
  const prev = images[i - 1];
  const next = images[i + 1];
  const to = (im: ImageRec) => `/projects/${projectId}/photos/${im.id}?step=${step}`;
  const go = (im: ImageRec | undefined, label: string, icon: ReactNode) =>
    im ? (
      <Tooltip label={im.filename}>
        <ActionIcon component={Link} to={to(im)} variant="default" aria-label={`${label}: ${im.filename}`}>
          {icon}
        </ActionIcon>
      </Tooltip>
    ) : (
      <ActionIcon variant="default" disabled aria-label={label}>
        {icon}
      </ActionIcon>
    );
  return (
    <div className="pager">
      {go(prev, "Previous photo", <IconChevronLeft size={16} />)}
      <span className="small muted num">
        Photo {i + 1} of {images.length}
      </span>
      {go(next, "Next photo", <IconChevronRight size={16} />)}
    </div>
  );
}

/** Per-photo state (zoom and pan) lives here and resets when the photo changes (keyed by id). */
function Workspace({ step, ...props }: Omit<StepProps, "view" | "setView"> & { step: StepKey }) {
  const [view, setView] = useState<View | null>(null);
  const p = { ...props, view, setView };
  switch (step) {
    case "area":
      return <AreaStep {...p} />;
    case "detect":
      return <DetectStep {...p} />;
    case "review":
      return <ReviewStep {...p} />;
    case "results":
      return <ResultsStep {...p} />;
    default:
      return <ScaleStep {...p} />;
  }
}

export function WorkspacePage() {
  const params = useParams();
  const projectId = Number(params.projectId);
  const imageId = Number(params.imageId);
  const [search, setSearch] = useSearchParams();
  const { data: project } = useProject(projectId);
  const { data: image, error } = useImage(imageId);
  const { data: images } = useProjectImages(projectId);
  const { data: field } = useScaleField(imageId);
  const settings = useEffectiveSettings(project);
  const { skip, busy: skipping } = useSkip(imageId, (s) => setSearch({ step: s }));
  const roiSource = image?.roi?.source;
  const hasRoi = !!(roiSource || image?.roi?.include?.length || image?.roi?.exclude?.length);
  const detected = image?.current_analysis_id != null;
  const running = image?.status === "queued" || image?.status === "running";
  // a new photo opens on the first step that needs a look: an assumed scale is worth checking
  const fallback: StepKey =
    detected || running
      ? "review"
      : !field?.ok || field.source === "default"
        ? "scale"
        : !hasRoi
          ? "area"
          : "detect";
  const pinStep = !!(image && project && settings && field) && !search.get("step");
  useEffect(() => {
    if (pinStep) setSearch({ step: fallback }, { replace: true });
  }, [pinStep, fallback, setSearch]);

  const crumbs = [
    { label: "Projects", to: "/" },
    { label: project?.name ?? "Project", to: `/projects/${projectId}` },
    { label: image?.filename ?? "Photo" },
  ];
  if (error || !image || !project || !settings) {
    return (
      <Frame crumbs={crumbs}>
        <main className="page">{error ? <LoadError error={error} /> : <Loading />}</main>
      </Frame>
    );
  }

  const step = (search.get("step") as StepKey | null) ?? fallback;
  const state: Partial<Record<StepKey, StepState>> = {
    scale: field?.ok ? (field.source === "default" ? "default" : "done") : undefined,
    area: roiSource === "default" ? "default" : hasRoi ? "done" : undefined,
    detect: detected ? "done" : undefined,
  };
  const go = (s: StepKey) => setSearch({ step: s });
  const allDefaults = () =>
    skip({ scale: true, area: true, detect: true }, (job) => (job || !detected ? "review" : "results"));

  return (
    <Frame crumbs={crumbs}>
      <div className="workspace">
        <div className="ws-head">
          <nav aria-label="Steps">
            <ol className="steps">
              {STEPS.map((s, n) => (
                <li key={s.key} className={state[s.key]}>
                  <Link to={`?step=${s.key}`} aria-current={step === s.key ? "step" : undefined}>
                    <span className="n" aria-hidden>
                      {state[s.key] ? <IconCheck size={12} stroke={3} /> : n + 1}
                    </span>
                    <span className="step-name">{s.label}</span>
                    {state[s.key] === "default" ? (
                      <span className="step-tag">default</span>
                    ) : state[s.key] === "done" ? (
                      <span className="visually-hidden"> (done)</span>
                    ) : null}
                  </Link>
                </li>
              ))}
            </ol>
          </nav>
          <div className="ws-head-tools">
            <Tooltip multiline w={300} withArrow
              label="Skips every step: the scale objects found (or the default scale), the whole photo less what is found to leave out, and detection with the default engine. What you have already set is kept.">
              <Button variant="default" size="compact-sm" loading={skipping} onClick={allDefaults}
                leftSection={<IconPlayerTrackNext size={14} aria-hidden />}>
                <span>Use defaults<span className="button-rest"> for all steps</span></span>
              </Button>
            </Tooltip>
            {images ? <Pager projectId={projectId} images={images} current={imageId} step={step} /> : null}
          </div>
        </div>
        <Workspace key={image.id} step={step} project={project} image={image} field={field}
          settings={settings} units={settings.report.units} go={go} />
      </div>
    </Frame>
  );
}
