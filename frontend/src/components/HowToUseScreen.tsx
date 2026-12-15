import { Cpu, Film, KeyRound, Sparkles } from "lucide-react";

interface HowToUseScreenProps {
  onOpenSettings: () => void;
}

export function HowToUseScreen({ onOpenSettings }: HowToUseScreenProps) {
  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <div className="glass-card p-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-xl font-bold text-slate-900 dark:text-white">
              How to use Foxet
            </h2>
            <p className="mt-1 text-sm text-slate-600 dark:text-slate-300">
              Everything runs locally on <span className="font-mono">127.0.0.1</span>.
              Only your final script queries and media searches touch external APIs.
            </p>
          </div>
          <button
            type="button"
            onClick={onOpenSettings}
            className="rounded-xl bg-gradient-to-r from-amber-500 to-rose-500 px-4 py-2 text-sm font-semibold text-white shadow-sm transition hover:opacity-95"
          >
            Configure API Keys
          </button>
        </div>
      </div>

      <div className="grid gap-4 md:grid-cols-2">
        <div className="glass-card space-y-3 p-5">
          <div className="flex items-center gap-2.5 text-amber-600 dark:text-amber-300">
            <KeyRound className="h-5 w-5" />
            <h3 className="font-semibold text-slate-900 dark:text-white">
              1. Free API Keys (Optional &amp; Stock)
            </h3>
          </div>
          <ul className="space-y-2 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
            <li>
              <strong className="text-slate-900 dark:text-white">Pexels:</strong>{" "}
              Request a free key at{" "}
              <a
                href="https://www.pexels.com/api/"
                target="_blank"
                rel="noreferrer"
                className="text-amber-600 underline dark:text-amber-300"
              >
                pexels.com/api
              </a>{" "}
              for HD commercial-safe stock videos.
            </li>
            <li>
              <strong className="text-slate-900 dark:text-white">Pixabay:</strong>{" "}
              Grab a free key at{" "}
              <a
                href="https://pixabay.com/api/docs/"
                target="_blank"
                rel="noreferrer"
                className="text-amber-600 underline dark:text-amber-300"
              >
                pixabay.com/api/docs
              </a>{" "}
              for parallel video coverage.
            </li>
            <li>
              <strong className="text-slate-900 dark:text-white">Google Gemini:</strong>{" "}
              Create a free key in{" "}
              <a
                href="https://aistudio.google.com/apikey"
                target="_blank"
                rel="noreferrer"
                className="text-amber-600 underline dark:text-amber-300"
              >
                Google AI Studio
              </a>
              . If omitted, Foxet automatically uses local keyword extraction.
            </li>
            <li>
              <strong className="text-slate-900 dark:text-white">Real Photos:</strong>{" "}
              Wikipedia, Wikimedia Commons, Openverse, and NASA are queried automatically for real people, landmarks, and historical events—no key required.
            </li>
          </ul>
        </div>

        <div className="glass-card space-y-3 p-5">
          <div className="flex items-center gap-2.5 text-sky-600 dark:text-sky-300">
            <Sparkles className="h-5 w-5" />
            <h3 className="font-semibold text-slate-900 dark:text-white">
              2. Full vs. Lite Visual Scoring
            </h3>
          </div>
          <div className="space-y-2 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
            <p>
              <strong className="text-slate-900 dark:text-white">Lite Mode (Default):</strong>{" "}
              Scores candidates instantaneously using aspect ratio fit, resolution, clip duration, entity focus, and semantic keyword overlap. Zero extra weights needed.
            </p>
            <p>
              <strong className="text-slate-900 dark:text-white">Full Mode:</strong>{" "}
              Runs a local OpenCLIP vision-language model on candidate thumbnails to judge visual relevance against your spoken line. Install with{" "}
              <code className="rounded bg-slate-200/80 px-1.5 py-0.5 font-mono text-[11px] dark:bg-white/10">
                pip install -e &quot;.[full]&quot;
              </code>
              . If weights are unavailable, Foxet gracefully falls back to Lite mode.
            </p>
          </div>
        </div>
      </div>

      <div className="glass-card space-y-4 p-5">
        <div className="flex items-center gap-2.5 text-emerald-600 dark:text-emerald-300">
          <Film className="h-5 w-5" />
          <h3 className="font-semibold text-slate-900 dark:text-white">
            3. Importing Your Export Folder into Your Video Editor
          </h3>
        </div>
        <p className="text-xs text-slate-600 dark:text-slate-300">
          Every export writes pre-cut aspect-matched clips (<span className="font-mono">001.mp4, 002.mp4, ...</span>), your original voiceover audio, word-synced <span className="font-mono">captions.srt</span>, <span className="font-mono">timeline.fcpxml</span>, and <span className="font-mono">CREDITS.txt</span>.
        </p>
        <div className="grid gap-3 md:grid-cols-3">
          <div className="glass-panel p-3.5 text-xs">
            <p className="font-semibold text-slate-900 dark:text-white">DaVinci Resolve</p>
            <p className="mt-1 text-slate-600 dark:text-slate-400">
              Choose <strong>File → Import → Timeline</strong> and select <span className="font-mono">timeline.fcpxml</span>. Drop <span className="font-mono">captions.srt</span> onto a subtitle track.
            </p>
          </div>
          <div className="glass-panel p-3.5 text-xs">
            <p className="font-semibold text-slate-900 dark:text-white">Adobe Premiere Pro</p>
            <p className="mt-1 text-slate-600 dark:text-slate-400">
              Use <strong>File → Import</strong> on <span className="font-mono">timeline.fcpxml</span> (or drag the numbered <span className="font-mono">001.mp4+</span> folder into a sequence) and import <span className="font-mono">captions.srt</span>.
            </p>
          </div>
          <div className="glass-panel p-3.5 text-xs">
            <p className="font-semibold text-slate-900 dark:text-white">CapCut Desktop</p>
            <p className="mt-1 text-slate-600 dark:text-slate-400">
              Select all numbered <span className="font-mono">001.mp4+</span> clips in order onto the main track, add your narration audio below, and import <span className="font-mono">captions.srt</span> via Text → Local Captions.
            </p>
          </div>
        </div>
        <div className="flex items-center gap-2 text-[11px] text-slate-500 dark:text-slate-400">
          <Cpu className="h-3.5 w-3.5" />
          <span>FFmpeg encoder rankings are benchmarked once on your hardware and cached locally for 7 days.</span>
        </div>
      </div>
    </div>
  );
}
