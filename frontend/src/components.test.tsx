import { MantineProvider } from "@mantine/core";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { useJobEvents } from "./api";
import { GradingChart, type GradingChartProps } from "./charts";
import { ProjectExports } from "./components";
import { theme } from "./lib";
import { BallSize } from "./workspace/ScaleStep";

const renderExports = (ready: boolean) =>
  render(
    <MantineProvider theme={theme}>
      <ProjectExports projectId={7} ready={ready} />
    </MantineProvider>,
  );

describe("ProjectExports", () => {
  it("links the report and every download, with the browser's time zone", async () => {
    renderExports(true);
    const offset = -new Date().getTimezoneOffset();
    const report = screen.getByRole("link", { name: /report/i });
    expect(report.getAttribute("href")).toBe(`/api/v1/projects/7/report?utc_offset_min=${offset}`);
    expect(report.getAttribute("target")).toBe("_blank");
    fireEvent.click(screen.getByRole("button", { name: /export/i }));
    const xlsx = await screen.findByRole("menuitem", { name: /excel workbook/i });
    expect(xlsx.getAttribute("href")).toBe(`/api/v1/projects/7/export.xlsx?utc_offset_min=${offset}`);
    expect(xlsx.hasAttribute("download")).toBe(true);
    const items = screen.getAllByRole("menuitem", { hidden: true }); // the dropdown is still fading in
    expect(items).toHaveLength(6); // workbook, four CSV tables, JSON
    const frag = items.find((e) => e.textContent?.trim().startsWith("Fragments")) as HTMLElement;
    expect(frag.getAttribute("href")).toBe(`/api/v1/projects/7/export/fragments.csv?utc_offset_min=${offset}`);
    const json = items.find((e) => e.textContent?.includes("All data")) as HTMLElement;
    expect(json.getAttribute("href")).toBe("/api/v1/projects/7/export.json");
  });

  it("is disabled until there are results", () => {
    renderExports(false);
    expect(screen.queryByRole("link")).toBeNull();
    expect(screen.getByRole("button", { name: /report/i }).hasAttribute("disabled")).toBe(true);
    expect(screen.getByRole("button", { name: /export/i }).hasAttribute("disabled")).toBe(true);
  });
});

describe("BallSize", () => {
  const renderSize = (units: "mm" | "in" = "mm") => {
    const onSave = vi.fn();
    render(
      <MantineProvider theme={theme}>
        <BallSize n={1} diameterM={0.25} units={units} onSave={onSave} />
      </MantineProvider>,
    );
    return { onSave, field: screen.getByRole("textbox", { name: "Diameter of ball 1" }) as HTMLInputElement };
  };

  it("saves a new diameter in metres when the field is left, and only then", () => {
    const { onSave, field } = renderSize();
    expect(field.value).toBe("250 mm");
    fireEvent.change(field, { target: { value: "300" } });
    expect(onSave).not.toHaveBeenCalled();
    fireEvent.blur(field);
    expect(onSave).toHaveBeenCalledExactlyOnceWith(0.3);
  });

  it("takes inches", () => {
    const { onSave, field } = renderSize("in");
    fireEvent.change(field, { target: { value: "10" } });
    fireEvent.blur(field);
    expect(onSave.mock.calls[0][0]).toBeCloseTo(0.254);
  });

  it("goes back to the saved diameter when left empty, and saves nothing unchanged", () => {
    const { onSave, field } = renderSize();
    fireEvent.change(field, { target: { value: "" } });
    fireEvent.blur(field);
    expect(field.value).toBe("250 mm");
    fireEvent.blur(field);
    expect(onSave).not.toHaveBeenCalled();
  });
});

const sizes = [0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64];
const props: GradingChartProps = {
  title: "Test curve",
  sizes,
  measured: [null, 0.12, 0.3, 0.55, 0.82, 0.97, null],
  xMin: 0.02,
  xMax: 0.32,
  models: [
    { key: "swebrec", label: "Swebrec", color: "#257de0", passing: [0.05, 0.13, 0.31, 0.54, 0.8, 0.96, 1], primary: true },
    { key: "rosin_rammler", label: "Rosin-Rammler", color: "#f47230", passing: [0.04, 0.12, 0.3, 0.56, 0.83, 0.97, 1] },
  ],
  band: { lower: sizes.map(() => 0.1), upper: sizes.map(() => 0.2), level: 0.9 },
  readOffs: [{ label: "P50", q: 0.5, value: 0.07, estimated: false }],
  units: "mm",
};

const renderChart = (p: Partial<GradingChartProps> = {}) =>
  render(
    <MantineProvider theme={theme}>
      <GradingChart {...props} {...p} />
    </MantineProvider>,
  );

describe("GradingChart", () => {
  it("names every series in the legend, primary model shown and others off", () => {
    renderChart();
    const legend = screen.getByRole("group", { name: "Series shown" });
    expect(within(legend).getByRole("button", { name: /Measured/ })).toHaveAttribute("aria-pressed", "true");
    expect(within(legend).getByRole("button", { name: /Swebrec \(primary\)/ })).toHaveAttribute("aria-pressed", "true");
    expect(within(legend).getByRole("button", { name: /Rosin-Rammler/ })).toHaveAttribute("aria-pressed", "false");
    expect(within(legend).getByRole("button", { name: /90% range/ })).toBeInTheDocument();
  });

  it("labels the read-off and the estimated region on the chart", () => {
    const { container } = renderChart();
    const text = container.querySelector("svg[role=img]")?.textContent ?? "";
    expect(text).toContain("P50 70 mm");
    expect(text).toContain("Estimated below 20 mm");
    expect(text).toContain("Passing (%)");
  });

  it("offers the same data as a table", () => {
    renderChart();
    fireEvent.click(screen.getByText("Table"));
    const table = screen.getByRole("table");
    const rows = within(table).getAllByRole("row");
    expect(within(rows[0]).getByText("Swebrec")).toBeInTheDocument();
    // sizes from 20 to 320 mm have measured values; 10 and 640 have model values only
    expect(rows.length).toBeGreaterThanOrEqual(6);
    expect(within(table).getByText("55%")).toBeInTheDocument();
  });

  it("shows the sieving points", () => {
    const { container } = renderChart({
      points: [{ key: "sieve-1", label: "Sieving 2026-12-07", sizes: [0.02, 0.1, 0.3], passing: [0.1, 0.6, 0.95] }],
    });
    const legend = screen.getByRole("group", { name: "Series shown" });
    expect(within(legend).getByRole("button", { name: /Sieving 2026-12-07/ })).toHaveAttribute("aria-pressed", "true");
    const marks = container.querySelectorAll("svg[role=img] rect title");
    expect([...marks].map((t) => t.textContent)).toContain("Sieving 2026-12-07: 60% passing 100 mm");
    fireEvent.click(within(legend).getByRole("button", { name: /Sieving/ }));
    expect(container.querySelectorAll("svg[role=img] rect title").length).toBe(0);
  });

  it("toggling a model adds it to the table", () => {
    renderChart();
    fireEvent.click(screen.getByRole("button", { name: /Rosin-Rammler/ }));
    fireEvent.click(screen.getByText("Table"));
    expect(within(screen.getByRole("table")).getByText("Rosin-Rammler")).toBeInTheDocument();
  });
});

const open = new Set<object>();
class FakeEventSource {
  constructor() {
    open.add(this);
  }
  addEventListener() {}
  removeEventListener() {}
  close() {
    open.delete(this);
  }
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

it("holds one stream while the page is visible and none while it is hidden", () => {
  vi.stubGlobal("EventSource", FakeEventSource);
  const state = vi.spyOn(document, "visibilityState", "get").mockReturnValue("visible");
  const change = (to: DocumentVisibilityState) =>
    act(() => {
      state.mockReturnValue(to);
      document.dispatchEvent(new Event("visibilitychange"));
    });
  const Probe = () => {
    useJobEvents();
    return null;
  };
  const view = render(
    <QueryClientProvider client={new QueryClient()}>
      <Probe />
    </QueryClientProvider>,
  );
  expect(open.size).toBe(1);
  change("hidden");
  expect(open.size).toBe(0);
  change("visible");
  change("visible");
  expect(open.size).toBe(1);
  act(() => void window.dispatchEvent(new Event("pagehide")));
  expect(open.size).toBe(0);
  view.unmount();
});
