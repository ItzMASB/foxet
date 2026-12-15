import { useEffect, useState } from "react";
import { getSettings } from "./api/client";
import { CreateScreen } from "./components/CreateScreen";
import { ProgressScreen } from "./components/ProgressScreen";
import { SettingsModal } from "./components/SettingsModal";
import type { JobStatus, SettingsResponse } from "./types/contract";

export function App() {
  const [settings, setSettings] = useState<SettingsResponse | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [activeJob, setActiveJob] = useState<JobStatus | null>(null);

  useEffect(() => {
    getSettings()
      .then(setSettings)
      .catch(() => {
        // Backend may not be running during isolated static preview.
      });
  }, []);

  return (
    <div className="min-h-screen bg-slate-950 px-4 py-8 text-slate-100">
      <header className="mx-auto mb-8 flex max-w-4xl items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white">
            Foxet
          </h1>
          <p className="text-sm text-slate-400">
            Local-first voiceover-to-B-roll timeline assembly
          </p>
        </div>
        <span className="rounded-full border border-slate-800 bg-slate-900 px-3 py-1 font-mono text-xs text-slate-400">
          Phase 1 · 127.0.0.1
        </span>
      </header>

      <main>
        {activeJob ? (
          <ProgressScreen
            initialJob={activeJob}
            onReset={() => setActiveJob(null)}
          />
        ) : (
          <CreateScreen
            settingsSummary={settings}
            onOpenSettings={() => setSettingsOpen(true)}
            onJobStarted={(job) => setActiveJob(job)}
          />
        )}
      </main>

      <SettingsModal
        key={settingsOpen ? "open" : "closed"}
        isOpen={settingsOpen}
        settings={settings}
        onClose={() => setSettingsOpen(false)}
        onSaved={(updated) => setSettings(updated)}
      />
    </div>
  );
}

export default App;
