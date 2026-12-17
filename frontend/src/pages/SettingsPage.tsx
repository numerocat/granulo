import { type AnalysisSettings, useSaveSiteSettings, useSiteSettings } from "../api";
import { Frame, LoadError, Loading, SettingsForm } from "../components";
import { notifyDone, notifyError } from "../lib";

export function SettingsPage() {
  const { data, error } = useSiteSettings();
  const save = useSaveSiteSettings();
  const value = data?.effective as unknown as AnalysisSettings | undefined;

  return (
    <Frame crumbs={[{ label: "Site settings" }]}>
      <main className="page narrow">
        <div className="page-head">
          <div>
            <h1 className="display">Site settings</h1>
            <p className="muted" style={{ margin: "6px 0 0" }}>
              Defaults for every project. A project can change any of them on its Details tab.
            </p>
          </div>
        </div>
        {error ? <LoadError error={error} /> : null}
        {value ? (
          <div className="panel pad">
            <SettingsForm
              key={JSON.stringify(value)}
              value={value}
              saving={save.isPending}
              onSave={(s) =>
                save.mutate(s, {
                  onSuccess: () => notifyDone("Site settings saved"),
                  onError: (e) => notifyError(e, "Could not save the settings"),
                })
              }
            />
          </div>
        ) : (
          <Loading />
        )}
      </main>
    </Frame>
  );
}
