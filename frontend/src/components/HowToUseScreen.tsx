import {
  Cpu,
  ExternalLink,
  FolderOutput,
  KeyRound,
  Settings,
  Sparkles,
} from "lucide-react";

interface HowToUseScreenProps {
  onOpenSettings: () => void;
}

export function HowToUseScreen({ onOpenSettings }: HowToUseScreenProps) {
  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <div className="glass-card p-6 sm:p-8">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h1 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
              How to use Foxet
            </h1>
            <p className="mt-1 text-sm text-slate-600 dark:text-slate-300">
              Turn raw voiceovers into organized, commercial-safe, editor-ready
              B-roll packs right on your machine.
            </p>
          </div>
          <button
            type="button"
            onClick={onOpenSettings}
            className="glass-btn inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold"
          >
            <Settings className="h-3.5 w-3.5" />
            <span>Open Settings</span>
          </button>
        </div>
      </div>

      {/* Step 1: Stock Media & Photo Archives */}
      <section className="glass-card space-y-4 p-6">
        <div className="flex items-center gap-2.5">
          <KeyRound className="h-5 w-5 text-amber-500" />
          <h2 className="text-base font-bold text-slate-900 dark:text-white">
            1. Stock Video &amp; Real Photo Archive Keys
          </h2>
        </div>

        <p className="text-sm text-slate-600 dark:text-slate-300">
          Foxet strictly filters out non-commercial licenses, AI-generated stock
          slop, and low-res uploads. Openverse, Wikimedia Commons, Wikipedia, and
          NASA Image Library work automatically with no keys. Add free keys in{" "}
          <strong>Settings</strong> to unlock HD video search and museum
          archives:
        </p>

        <div className="grid gap-3 sm:grid-cols-2">
          <div className="glass-panel p-4">
            <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
              Pixabay API Key (HD Video + Photos)
            </h3>
            <p className="mt-1 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
              Free commercial-safe HD stock film clips and photos. Sign in and
              copy your key from the Pixabay API docs.
            </p>
            <a
              href="https://pixabay.com/api/docs/"
              target="_blank"
              rel="noreferrer"
              className="mt-2 inline-flex items-center gap-1 text-xs font-medium text-amber-700 hover:underline dark:text-amber-300"
            >
              <span>pixabay.com/api/docs</span>
              <ExternalLink className="h-3 w-3" />
            </a>
          </div>

          <div className="glass-panel p-4">
            <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
              Coverr API Key (HD Curated Video)
            </h3>
            <p className="mt-1 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
              Request a free developer key (50 requests/hour free tier) for
              cinematic real-world footage with zero AI clips.
            </p>
            <a
              href="https://coverr.co/developers"
              target="_blank"
              rel="noreferrer"
              className="mt-2 inline-flex items-center gap-1 text-xs font-medium text-amber-700 hover:underline dark:text-amber-300"
            >
              <span>coverr.co/developers</span>
              <ExternalLink className="h-3 w-3" />
            </a>
          </div>

          <div className="glass-panel p-4">
            <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
              Smithsonian Open Access (Optional)
            </h3>
            <p className="mt-1 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
              CC0 public-domain museum artifacts, science specimens, and
              historical photography using a free api.data.gov key.
            </p>
            <a
              href="https://api.data.gov/signup/"
              target="_blank"
              rel="noreferrer"
              className="mt-2 inline-flex items-center gap-1 text-xs font-medium text-amber-700 hover:underline dark:text-amber-300"
            >
              <span>api.data.gov/signup</span>
              <ExternalLink className="h-3 w-3" />
            </a>
          </div>

          <div className="glass-panel p-4">
            <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
              Europeana Archive (Optional)
            </h3>
            <p className="mt-1 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
              Open-licensed European heritage photographs and editorial records
              via a free Europeana wskey.
            </p>
            <a
              href="https://pro.europeana.eu/page/get-api"
              target="_blank"
              rel="noreferrer"
              className="mt-2 inline-flex items-center gap-1 text-xs font-medium text-amber-700 hover:underline dark:text-amber-300"
            >
              <span>pro.europeana.eu/page/get-api</span>
              <ExternalLink className="h-3 w-3" />
            </a>
          </div>
        </div>
      </section>

      {/* Step 2: Multi-Failover AI & Visual Scoring */}
      <section className="glass-card space-y-4 p-6">
        <div className="flex items-center gap-2.5">
          <Sparkles className="h-5 w-5 text-amber-500" />
          <h2 className="text-base font-bold text-slate-900 dark:text-white">
            2. Multi-Failover AI Keys &amp; Visual Verification
          </h2>
        </div>

        <p className="text-sm leading-relaxed text-slate-600 dark:text-slate-300">
          Foxet supports 7 prioritized AI slots so one rate limit never stalls a
          long script. Add up to 4 <strong>Google Gemini</strong> keys (from{" "}
          <a
            href="https://aistudio.google.com/apikey"
            target="_blank"
            rel="noreferrer"
            className="font-medium text-amber-700 hover:underline dark:text-amber-300"
          >
            aistudio.google.com/apikey
          </a>
          ) alongside <strong>OpenRouter</strong>, <strong>Groq</strong>, or a
          local <strong>Ollama</strong> server, reorder priorities in Settings,
          and click <strong>Test</strong> to verify any slot before generating.
        </p>

        <div className="grid gap-3 sm:grid-cols-3">
          <div className="glass-panel p-4">
            <h3 className="flex items-center gap-1.5 text-sm font-semibold text-slate-900 dark:text-white">
              <Sparkles className="h-4 w-4 text-amber-500" />
              <span>AI Vision (Recommended)</span>
            </h3>
            <p className="mt-1 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
              Inspects candidate thumbnails via your enabled Gemini or OpenRouter
              vision slot to reject AI-looking or off-topic clips automatically.
            </p>
          </div>
          <div className="glass-panel p-4">
            <h3 className="flex items-center gap-1.5 text-sm font-semibold text-slate-900 dark:text-white">
              <Cpu className="h-4 w-4 text-amber-500" />
              <span>Local OpenCLIP (Full)</span>
            </h3>
            <p className="mt-1 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
              Scores candidate frames offline on your CPU/GPU when optional{" "}
              <code>.[full]</code> weights are installed.
            </p>
          </div>
          <div className="glass-panel p-4">
            <h3 className="flex items-center gap-1.5 text-sm font-semibold text-slate-900 dark:text-white">
              <Cpu className="h-4 w-4 text-slate-500" />
              <span>Metadata Only (Lite)</span>
            </h3>
            <p className="mt-1 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
              Zero-weight theme &amp; tag scoring — instant even with no GPU or
              vision API credits.
            </p>
          </div>
        </div>
      </section>

      {/* Step 3: Importing into CapCut, DaVinci Resolve, & Premiere */}
      <section className="glass-card space-y-3 p-6">
        <div className="flex items-center gap-2.5">
          <FolderOutput className="h-5 w-5 text-amber-500" />
          <h2 className="text-base font-bold text-slate-900 dark:text-white">
            3. Importing into CapCut, DaVinci Resolve, &amp; Premiere Pro
          </h2>
        </div>

        <p className="text-sm text-slate-600 dark:text-slate-300">
          Every completed export is organized cleanly for drag-and-drop editing
          (and preserved inside the downloadable ZIP):
        </p>

        <ul className="list-disc space-y-1.5 pl-5 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
          <li>
            <strong>CapCut Desktop:</strong> Import the <code>clips/</code>{" "}
            folder (<code>001.mp4</code>, <code>002.mp4</code>, &hellip; sorted
            in exact spoken order) onto the main video track, drop the file in{" "}
            <code>audio/</code> underneath, and go to{" "}
            <em>Text &rarr; Local Captions &rarr; Import</em> to load{" "}
            <code>captions.srt</code>.
          </li>
          <li>
            <strong>DaVinci Resolve &amp; Adobe Premiere Pro:</strong> Use{" "}
            <em>File &rarr; Import &rarr; Timeline &rarr; XML</em> and pick{" "}
            <code>timeline.fcpxml</code> to open synced tracks automatically.
          </li>
          <li>
            <strong>CREDITS.txt:</strong> Ready-to-paste creator, license, and
            source attributions (including Videos by Coverr and Wikimedia/NASA
            credits).
          </li>
        </ul>
      </section>
    </div>
  );
}
