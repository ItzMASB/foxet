import { useState } from "react";
import {
  AlertTriangle,
  ArrowLeftRight,
  Check,
  ExternalLink,
  Image as ImageIcon,
  Video as VideoIcon,
} from "lucide-react";
import type { MediaClip, MediaProvider, Scene } from "../types/contract";

interface SceneCardProps {
  scene: Scene;
  onSwapAlternate: (sceneId: string, alternate: MediaClip) => void;
  onChangeTrimStart: (sceneId: string, trimStartSec: number) => void;
  onClearNeedsReview: (sceneId: string) => void;
}

const PROVIDER_COLORS: Record<MediaProvider, string> = {
  coverr: "bg-teal-500",
  pexels: "bg-emerald-500",
  pixabay: "bg-lime-500",
  openverse: "bg-violet-500",
  wikimedia: "bg-sky-500",
  wikipedia: "bg-indigo-500",
  nasa: "bg-amber-500",
  smithsonian: "bg-cyan-500",
  europeana: "bg-purple-500",
};

const PROVIDER_LABELS: Record<MediaProvider, string> = {
  coverr: "Videos by Coverr",
  pexels: "Pexels",
  pixabay: "Pixabay",
  openverse: "Openverse",
  wikimedia: "Wikimedia Commons",
  wikipedia: "Wikipedia",
  nasa: "NASA Image Library",
  smithsonian: "Smithsonian Open Access",
  europeana: "Europeana",
};

export function SceneCard({
  scene,
  onSwapAlternate,
  onChangeTrimStart,
  onClearNeedsReview,
}: SceneCardProps) {
  const [swapOpen, setSwapOpen] = useState(false);

  const selected = scene.selected_clip;
  const maxTrim =
    selected && selected.media_type === "video" && selected.duration_sec
      ? Math.max(0, Number((selected.duration_sec - 0.1).toFixed(2)))
      : 0;

  return (
    <article
      aria-label={`Scene ${scene.index + 1}`}
      className="glass-card overflow-hidden p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className="rounded-lg bg-slate-200/80 px-2 py-0.5 font-mono text-xs font-semibold text-slate-800 dark:bg-white/10 dark:text-slate-100">
            {scene.start_sec.toFixed(1)}s – {scene.end_sec.toFixed(1)}s
          </span>
          <span className="rounded-lg bg-amber-500/15 px-2 py-0.5 font-mono text-[11px] font-semibold text-amber-700 dark:text-amber-300">
            {scene.match_score !== null
              ? `MATCH ${scene.match_score.toFixed(2)}`
              : "NO MATCH"}
          </span>
          {scene.is_hook && (
            <span className="rounded-lg bg-rose-500/15 px-2 py-0.5 text-[11px] font-semibold text-rose-700 dark:text-rose-300">
              Hook
            </span>
          )}
          {scene.needs_review && (
            <button
              type="button"
              onClick={() => onClearNeedsReview(scene.id)}
              title={scene.review_reason || "Click to mark reviewed"}
              className="inline-flex items-center gap-1 rounded-lg bg-rose-500/15 px-2 py-0.5 text-[11px] font-semibold text-rose-700 transition hover:bg-rose-500/25 dark:text-rose-200"
            >
              <AlertTriangle className="h-3 w-3" />
              <span>Needs review</span>
              <Check className="ml-0.5 h-3 w-3 opacity-75" />
            </button>
          )}
        </div>

        <button
          type="button"
          onClick={() => setSwapOpen((prev) => !prev)}
          disabled={scene.alternates.length === 0}
          className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 bg-white/80 px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:border-amber-500/60 hover:text-slate-900 disabled:cursor-not-allowed disabled:opacity-50 dark:border-white/15 dark:bg-slate-950/60 dark:text-slate-200 dark:hover:text-white"
        >
          <ArrowLeftRight className="h-3.5 w-3.5" />
          <span>
            Swap Alternate ({scene.alternates.length})
          </span>
        </button>
      </div>

      <blockquote className="mt-3 text-sm font-medium leading-relaxed text-slate-900 dark:text-slate-100">
        &ldquo;{scene.spoken_line}&rdquo;
      </blockquote>

      {selected && scene.review_reason && (
        <p className="mt-2 flex items-start gap-1.5 rounded-xl border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-800 dark:text-amber-200">
          <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
          <span>{scene.review_reason}</span>
        </p>
      )}

      {swapOpen && scene.alternates.length > 0 && (
        <div className="glass-panel mt-3 space-y-2 p-3">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              Choose Alternate Clip
            </span>
            <button
              type="button"
              onClick={() => setSwapOpen(false)}
              className="text-xs text-slate-500 hover:text-slate-800 dark:text-slate-400 dark:hover:text-white"
            >
              Close
            </button>
          </div>
          <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
            {scene.alternates.map((alt) => {
              const thumb = alt.thumbnail_url || alt.image_url;
              return (
                <button
                  key={alt.id}
                  type="button"
                  onClick={() => {
                    onSwapAlternate(scene.id, alt);
                    setSwapOpen(false);
                  }}
                  className="group flex flex-col overflow-hidden rounded-xl border border-slate-200 bg-white/80 text-left transition hover:border-amber-500 dark:border-white/10 dark:bg-slate-900/70"
                >
                  <div className="relative aspect-video w-full bg-slate-200 dark:bg-slate-800">
                    {thumb ? (
                      <img
                        src={thumb}
                        alt={alt.title || alt.id}
                        className="h-full w-full object-cover"
                      />
                    ) : (
                      <div className="flex h-full items-center justify-center text-slate-400">
                        <VideoIcon className="h-5 w-5" />
                      </div>
                    )}
                    <span className="absolute right-1.5 top-1.5 rounded bg-slate-950/75 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-white">
                      {alt.match_score.toFixed(2)}
                    </span>
                  </div>
                  <div className="space-y-0.5 p-2">
                    <p className="line-clamp-1 text-xs font-semibold text-slate-900 group-hover:text-amber-600 dark:text-slate-100 dark:group-hover:text-amber-300">
                      {alt.title || alt.id}
                    </p>
                    <p className="text-[10px] uppercase text-slate-500 dark:text-slate-400">
                      {PROVIDER_LABELS[alt.provider]} · {alt.media_type}
                    </p>
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      )}

      <div className="mt-4">
        {selected ? (
          <div className="overflow-hidden rounded-xl border border-slate-200/80 bg-slate-950 dark:border-white/10">
            {selected.media_type === "image" ? (
              <img
                src={selected.image_url || selected.thumbnail_url || ""}
                alt={selected.title || scene.visual_query}
                className="aspect-video w-full object-cover"
              />
            ) : (
              <video
                controls
                preload="metadata"
                poster={selected.thumbnail_url ?? undefined}
                src={selected.preview_url || selected.video_url || undefined}
                className="aspect-video w-full bg-black object-contain"
              />
            )}
          </div>
        ) : (
          <div className="flex aspect-video w-full flex-col items-center justify-center rounded-xl border border-dashed border-slate-300 bg-slate-100/60 p-4 text-center dark:border-white/15 dark:bg-slate-950/50">
            <VideoIcon className="mb-2 h-6 w-6 text-slate-400" />
            <p className="text-xs font-medium text-slate-600 dark:text-slate-300">
              No matching clip selected for this scene
            </p>
            <p className="mt-0.5 max-w-md text-[11px] text-slate-500 dark:text-slate-400">
              {scene.review_reason
                ? scene.review_reason
                : scene.alternates.length > 0
                ? "Pick an alternate above, or export will use a verified alternate / black filler."
                : "Export will render a black filler clip matching scene duration."}
            </p>
          </div>
        )}
      </div>

      {selected && selected.media_type === "video" && (
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600 dark:text-slate-400">
          <label
            htmlFor={`trim-${scene.id}`}
            className="flex items-center gap-2"
          >
            <span>Trim start (sec):</span>
            <input
              id={`trim-${scene.id}`}
              type="number"
              min={0}
              max={maxTrim}
              step={0.1}
              value={selected.trim_start_sec}
              onChange={(e) => {
                const raw = Number.parseFloat(e.target.value);
                const safe = Number.isFinite(raw)
                  ? Math.min(maxTrim, Math.max(0, raw))
                  : 0;
                onChangeTrimStart(scene.id, Number(safe.toFixed(2)));
              }}
              className="w-20 rounded-lg border border-slate-300 bg-white/80 px-2 py-1 font-mono text-xs text-slate-900 focus:border-amber-500 focus:outline-none dark:border-white/15 dark:bg-slate-950/70 dark:text-slate-100"
            />
          </label>
          {selected.duration_sec !== null && (
            <span className="font-mono text-[11px]">
              Source length: {selected.duration_sec.toFixed(1)}s
            </span>
          )}
        </div>
      )}

      <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-slate-200/80 pt-3 text-xs dark:border-white/10">
        {selected && scene.source_attribution ? (
          <>
            <div className="flex items-center gap-2">
              <span
                className={`h-2 w-2 rounded-full ${
                  PROVIDER_COLORS[selected.provider]
                }`}
              />
              <span className="font-medium text-slate-700 dark:text-slate-200">
                {PROVIDER_LABELS[selected.provider]}
              </span>
              <span className="inline-flex items-center gap-1 rounded bg-slate-200/80 px-1.5 py-0.5 text-[10px] font-bold uppercase text-slate-700 dark:bg-white/10 dark:text-slate-200">
                {selected.media_type === "image" ? (
                  <ImageIcon className="h-2.5 w-2.5" />
                ) : (
                  <VideoIcon className="h-2.5 w-2.5" />
                )}
                {selected.media_type === "image" ? "PHOTO" : "VIDEO"}
              </span>
              <span className="text-[11px] text-slate-500 dark:text-slate-400">
                · {scene.source_attribution.license}
              </span>
            </div>

            <a
              href={scene.source_attribution.source_url}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 font-medium text-amber-700 hover:underline dark:text-amber-300"
            >
              <span>View Source</span>
              <ExternalLink className="h-3 w-3" />
            </a>
          </>
        ) : (
          <span className="text-[11px] text-slate-500 dark:text-slate-400">
            Query ({scene.visual_query_source}): {scene.visual_query}
          </span>
        )}
      </div>
    </article>
  );
}
