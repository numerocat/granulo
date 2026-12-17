import { Button } from "@mantine/core";
import { Link } from "react-router";
import { type AnalysisSettings, useSiteSettings, useTrends } from "../api";
import { TrendChart, type TrendPoint } from "../charts";
import { Empty, Frame, LoadError, Loading } from "../components";
import { date, pct, plural, sizeNumber } from "../lib";

export function TrendsPage() {
  const { data, error } = useTrends();
  const { data: site } = useSiteSettings();
  const units = (site?.effective as unknown as AnalysisSettings | undefined)?.report.units ?? "mm";

  if (error || !data) {
    return (
      <Frame crumbs={[{ label: "Trends" }]}>
        <main className="page">{error ? <LoadError error={error} /> : <Loading />}</main>
      </Frame>
    );
  }

  const rows = data.projects.filter((b) => b.p50 != null || b.p80 != null);
  const waiting = data.projects.length - rows.length;
  const points: TrendPoint[] = rows.map((b) => ({
    key: b.project_id,
    name: b.name,
    when: b.dated_at ?? b.created_at,
    p50: b.p50 ?? null,
    p80: b.p80 ?? null,
    estimated50: b.p50_source === "model",
    estimated80: b.p80_source === "model",
  }));

  return (
    <Frame crumbs={[{ label: "Trends" }]}>
      <main className="page">
        <div className="page-head">
          <div>
            <h1 className="display">Trends</h1>
            <p className="muted" style={{ margin: "6px 0 0" }}>
              Results of every project with analysed photos, by date.
              {waiting ? ` ${plural(waiting, "project")} without results yet ${waiting === 1 ? "is" : "are"} left out.` : ""}
            </p>
          </div>
        </div>

        {!rows.length ? (
          <Empty title="No results yet"
            action={
              <Button component={Link} to="/" variant="default">
                Go to the projects
              </Button>
            }>
            Trends appear once photos of at least one project have been analysed.
          </Empty>
        ) : (
          <div className="results-grid">
            <section className="panel pad span-2">
              <h2 className="h2">P50 and P80 by project</h2>
              <TrendChart points={points} units={units} />
            </section>

            <section className="panel pad span-2">
              <h2 className="h2">Projects</h2>
              <div style={{ overflowX: "auto" }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Project</th>
                      <th>Date</th>
                      <th className="r wide-only">Photos</th>
                      <th className="r">P80 ({units})</th>
                      <th className="r">P50 ({units})</th>
                      <th className="r wide-only">Mean size ({units})</th>
                      <th className="r">Fines</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((b) => (
                      <tr key={b.project_id}>
                        <td>
                          <Link to={`/projects/${b.project_id}?tab=results`}>{b.name}</Link>
                          {b.location ? <div className="small muted">{b.location}</div> : null}
                        </td>
                        <td>{date(b.dated_at ?? b.created_at)}</td>
                        <td className="r wide-only">{b.n_photos}</td>
                        <td className="r">
                          {b.p80_source === "model" ? "≈ " : ""}
                          {sizeNumber(b.p80, units)}
                        </td>
                        <td className="r">
                          {b.p50_source === "model" ? "≈ " : ""}
                          {sizeNumber(b.p50, units)}
                        </td>
                        <td className="r wide-only">{sizeNumber(b.mean, units)}</td>
                        <td className="r">{pct(b.fines)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>

          </div>
        )}
      </main>
    </Frame>
  );
}
