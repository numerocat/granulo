import { Button, Modal, Textarea, TextInput } from "@mantine/core";
import { IconPlus } from "@tabler/icons-react";
import { type FormEvent, useState } from "react";
import { Link, useNavigate } from "react-router";
import { useCreateProject, useProjects } from "../api";
import { Empty, Frame, LoadError, Loading } from "../components";
import { date, dateTime, localInputValue, notifyError, pct, sizeNumber, useUnits } from "../lib";

type Summary = {
  p50?: number | null;
  p80?: number | null;
  mean?: number | null;
  fines?: number | null;
  n_photos?: number;
};

export function NewProjectModal({ opened, onClose }: { opened: boolean; onClose: () => void }) {
  const create = useCreateProject();
  const navigate = useNavigate();
  const [name, setName] = useState("");
  const [when, setWhen] = useState(localInputValue);
  const [location, setLocation] = useState("");
  const [notes, setNotes] = useState("");

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    try {
      const b = await create.mutateAsync({
        name: name.trim(),
        dated_at: when ? new Date(when).toISOString() : null,
        location: location.trim(),
        notes: notes.trim(),
      });
      onClose();
      navigate(`/projects/${b.id}`);
    } catch (err) {
      notifyError(err, "Could not create the project");
    }
  };

  return (
    <Modal opened={opened} onClose={onClose} title={<span className="h2">New project</span>} size="md">
      <form onSubmit={submit} style={{ display: "grid", gap: 14 }}>
        <TextInput label="Name" placeholder="e.g. 3480-127" required data-autofocus value={name}
          onChange={(e) => setName(e.currentTarget.value)} />
        <TextInput label="Date" type="datetime-local" value={when} onChange={(e) => setWhen(e.currentTarget.value)} />
        <TextInput label="Location" placeholder="Pit, bench or stockpile" value={location}
          onChange={(e) => setLocation(e.currentTarget.value)} />
        <Textarea label="Notes" autosize minRows={2} value={notes} onChange={(e) => setNotes(e.currentTarget.value)} />
        <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
          <Button variant="default" onClick={onClose}>
            Cancel
          </Button>
          <Button type="submit" loading={create.isPending} disabled={!name.trim()}>
            Create project
          </Button>
        </div>
      </form>
    </Modal>
  );
}

export function ProjectsPage() {
  const { data: projects, isLoading, error } = useProjects();
  const units = useUnits();
  const [open, setOpen] = useState(false);
  const navigate = useNavigate();

  return (
    <Frame>
      <main className="page">
        <div className="page-head">
          <div>
            <h1 className="display">Projects</h1>
            <p className="muted" style={{ margin: "6px 0 0" }}>
              Each project gathers photos of the same rock and merges them into one size curve.
            </p>
          </div>
          {projects?.length ? (
            <Button leftSection={<IconPlus size={16} aria-hidden />} onClick={() => setOpen(true)}>
              New project
            </Button>
          ) : null}
        </div>

        {isLoading ? <Loading /> : null}
        {error ? <LoadError error={error} /> : null}
        {projects && !projects.length ? (
          <Empty
            title="No projects yet"
            action={
              <Button leftSection={<IconPlus size={16} aria-hidden />} onClick={() => setOpen(true)}>
                New project
              </Button>
            }
          >
            Create a project, then add the photos of the rock you want to measure.
          </Empty>
        ) : null}
        {projects?.length ? (
          <div className="panel table-panel">
            <table className="data-table rows-link">
              <thead>
                <tr>
                  <th>Project</th>
                  <th className="wide-only">Date</th>
                  <th className="r wide-only">Photos analysed</th>
                  <th className="r">P80 ({units})</th>
                  <th className="r">P50 ({units})</th>
                  <th className="r wide-only">Mean size ({units})</th>
                  <th className="r">Fines</th>
                  <th className="wide-only">Last change</th>
                </tr>
              </thead>
              <tbody>
                {projects.map((b) => {
                  const s = b.summary as Summary;
                  return (
                    <tr key={b.id} onClick={() => navigate(`/projects/${b.id}`)}>
                      <td>
                        <Link to={`/projects/${b.id}`} className="strong" onClick={(e) => e.stopPropagation()}>
                          {b.name}
                        </Link>
                        {b.location ? <div className="small muted">{b.location}</div> : null}
                      </td>
                      <td className="wide-only">{date(b.dated_at)}</td>
                      <td className="r wide-only">
                        {b.n_analysed ?? 0} of {b.n_images ?? 0}
                      </td>
                      <td className="r">{sizeNumber(s.p80, units)}</td>
                      <td className="r">{sizeNumber(s.p50, units)}</td>
                      <td className="r wide-only">{sizeNumber(s.mean, units)}</td>
                      <td className="r">{pct(s.fines)}</td>
                      <td className="muted wide-only">{dateTime(b.last_activity ?? b.updated_at)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : null}
      </main>
      <NewProjectModal opened={open} onClose={() => setOpen(false)} />
    </Frame>
  );
}
