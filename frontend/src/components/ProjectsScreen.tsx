import {
  AlertTriangle,
  ArrowUpDown,
  Camera,
  Check,
  Download,
  ExternalLink,
  FolderKanban,
  HardDrive,
  Loader2,
  Pencil,
  PlusCircle,
  RefreshCw,
  Search,
  Trash2,
  X,
} from "lucide-react";
import { useMemo, useState } from "react";
import {
  deleteProject,
  getExportZipDownloadUrl,
  renameProject,
} from "../api/client";
import type { ProjectSummary } from "../types/contract";
import { formatBytes, formatDurationShort } from "../utils/format";

type ProjectSortMode = "newest" | "oldest" | "largest" | "name";

interface ProjectsScreenProps {
  projects: ProjectSummary[];
  loading: boolean;
  activeEditorProjectId: string | null;
  openingProjectId: string | null;
  onRefresh: () => Promise<void> | void;
  onOpenProject: (projectId: string) => void;
  onCreateNew: () => void;
  onBeforeDeleteProject: (projectId: string) => Promise<void> | void;
  onProjectRenamed: (updated: ProjectSummary) => void;
  onProjectDeleted: (
    projectId: string,
    projectName: string,
    freedBytes: number,
  ) => void;
}

function formatDateLabel(isoDate: string): string {
  const parsed = new Date(isoDate);
  if (Number.isNaN(parsed.getTime())) {
    return isoDate;
  }
  return parsed.toLocaleDateString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
  });
}

function exportBadgeStyle(status: ProjectSummary["latest_export_status"]): {
  label: string;
  classes: string;
} {
  switch (status) {
    case "completed":
      return {
        label: "Exported",
        classes:
          "bg-emerald-500/15 text-emerald-700 dark:bg-emerald-400/15 dark:text-emerald-300",
      };
    case "running":
    case "queued":
      return {
        label: status === "running" ? "Exporting" : "Export queued",
        classes:
          "bg-amber-500/15 text-amber-800 dark:bg-amber-400/15 dark:text-amber-300",
      };
    case "failed":
      return {
        label: "Export failed",
        classes:
          "bg-rose-500/15 text-rose-700 dark:bg-rose-400/15 dark:text-rose-300",
      };
    case "cancelled":
      return {
        label: "Export cancelled",
        classes:
          "bg-slate-200/80 text-slate-700 dark:bg-white/10 dark:text-slate-300",
      };
    default:
      return {
        label: "Not exported",
        classes:
          "bg-slate-200/70 text-slate-600 dark:bg-white/10 dark:text-slate-400",
      };
  }
}

export function ProjectsScreen({
  projects,
  loading,
  activeEditorProjectId,
  openingProjectId,
  onRefresh,
  onOpenProject,
  onCreateNew,
  onBeforeDeleteProject,
  onProjectRenamed,
  onProjectDeleted,
}: ProjectsScreenProps) {
  const [searchQuery, setSearchQuery] = useState("");
  const [sortMode, setSortMode] = useState<ProjectSortMode>("newest");

  const [editingId, setEditingId] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState("");
  const [renameSaving, setRenameSaving] = useState(false);
  const [renameError, setRenameError] = useState<string | null>(null);

  const [deleteTarget, setDeleteTarget] = useState<ProjectSummary | null>(null);
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);

  const totalDiskBytes = useMemo(
    () => projects.reduce((sum, item) => sum + (item.disk_size_bytes || 0), 0),
    [projects],
  );

  const filteredProjects = useMemo(() => {
    const query = searchQuery.trim().toLowerCase();
    const list = query
      ? projects.filter((proj) => proj.name.toLowerCase().includes(query))
      : [...projects];

    list.sort((a, b) => {
      if (sortMode === "name") {
        return a.name.localeCompare(b.name, undefined, { sensitivity: "base" });
      }
      if (sortMode === "largest") {
        return (b.disk_size_bytes || 0) - (a.disk_size_bytes || 0);
      }
      const timeA = Date.parse(a.updated_at || a.created_at) || 0;
      const timeB = Date.parse(b.updated_at || b.created_at) || 0;
      return sortMode === "oldest" ? timeA - timeB : timeB - timeA;
    });

    return list;
  }, [projects, searchQuery, sortMode]);

  const startRename = (project: ProjectSummary) => {
    setEditingId(project.id);
    setRenameDraft(project.name);
    setRenameError(null);
  };

  const cancelRename = () => {
    setEditingId(null);
    setRenameDraft("");
    setRenameError(null);
  };

  const submitRename = async (projectId: string) => {
    const trimmed = renameDraft.trim();
    if (!trimmed) {
      setRenameError("Project name cannot be empty.");
      return;
    }
    setRenameSaving(true);
    setRenameError(null);
    try {
      const updated = await renameProject(projectId, trimmed);
      onProjectRenamed(updated);
      setEditingId(null);
      setRenameDraft("");
    } catch (err) {
      setRenameError(
        err instanceof Error ? err.message : "Failed to rename project",
      );
    } finally {
      setRenameSaving(false);
    }
  };

  const openDeleteModal = (project: ProjectSummary) => {
    setDeleteTarget(project);
    setDeleteError(null);
  };

  const closeDeleteModal = () => {
    if (deleting) {
      return;
    }
    setDeleteTarget(null);
    setDeleteError(null);
  };

  const confirmDelete = async () => {
    if (!deleteTarget) {
      return;
    }
    const target = deleteTarget;
    setDeleting(true);
    setDeleteError(null);
    try {
      // Unmount open Editor preview first so Windows media handles are released before DELETE.
      await onBeforeDeleteProject(target.id);
      const response = await deleteProject(target.id);
      setDeleteTarget(null);
      onProjectDeleted(target.id, target.name, response.freed_bytes);
    } catch (err) {
      setDeleteError(
        err instanceof Error ? err.message : "Failed to delete project",
      );
    } finally {
      setDeleting(false);
    }
  };

  return (
    <div className="mx-auto max-w-6xl space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
            Projects
          </h1>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-300">
            Reopen timelines, download exported ZIP bundles, rename projects, or
            permanently reclaim disk space.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <div className="inline-flex items-center gap-2 rounded-xl border border-slate-200/80 bg-white/75 px-3 py-2 text-xs font-semibold text-slate-700 backdrop-blur dark:border-white/10 dark:bg-white/5 dark:text-slate-200">
            <HardDrive className="h-3.5 w-3.5 text-amber-500" />
            <span>
              {projects.length} {projects.length === 1 ? "project" : "projects"} ·{" "}
              {formatBytes(totalDiskBytes)} on disk
            </span>
          </div>

          <button
            type="button"
            onClick={() => void onRefresh()}
            disabled={loading}
            className="glass-btn inline-flex items-center gap-1.5 px-3 py-2 text-xs font-semibold"
          >
            <RefreshCw
              className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`}
            />
            <span>Refresh</span>
          </button>

          <button
            type="button"
            onClick={onCreateNew}
            className="primary-gradient-btn inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold"
          >
            <PlusCircle className="h-3.5 w-3.5" />
            <span>New project</span>
          </button>
        </div>
      </div>

      {/* Search and sort controls */}
      <section className="glass-card flex flex-col gap-3 p-4 sm:flex-row sm:items-center sm:justify-between">
        <div className="relative flex-1">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
          <input
            type="search"
            aria-label="Search projects"
            value={searchQuery}
            onChange={(event) => setSearchQuery(event.target.value)}
            placeholder="Search projects by name..."
            className="glass-input w-full pl-9 pr-3 py-2 text-sm"
          />
        </div>

        <div className="flex items-center gap-2">
          <ArrowUpDown className="h-4 w-4 shrink-0 text-slate-400" />
          <label
            htmlFor="project-sort-select"
            className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400"
          >
            Sort
          </label>
          <select
            id="project-sort-select"
            aria-label="Sort projects"
            value={sortMode}
            onChange={(event) =>
              setSortMode(event.target.value as ProjectSortMode)
            }
            className="glass-input py-1.5 pl-3 pr-8 text-xs font-semibold"
          >
            <option value="newest">Newest</option>
            <option value="oldest">Oldest</option>
            <option value="largest">Largest size</option>
            <option value="name">Name</option>
          </select>
        </div>
      </section>

      {/* Project list or empty states */}
      {projects.length === 0 ? (
        <section className="glass-card flex flex-col items-center justify-center p-12 text-center">
          <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-amber-500/15 text-amber-600 dark:text-amber-300">
            <FolderKanban className="h-6 w-6" />
          </div>
          <h2 className="mt-4 text-base font-semibold text-slate-900 dark:text-white">
            No saved projects yet
          </h2>
          <p className="mt-1 max-w-md text-xs text-slate-500 dark:text-slate-400">
            Upload an MP3 or WAV voiceover on the Create tab to generate your
            first B-roll timeline.
          </p>
          <button
            type="button"
            onClick={onCreateNew}
            className="primary-gradient-btn mt-5 inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold"
          >
            <PlusCircle className="h-3.5 w-3.5" />
            <span>Create first project</span>
          </button>
        </section>
      ) : filteredProjects.length === 0 ? (
        <section className="glass-card p-8 text-center">
          <p className="text-sm font-medium text-slate-700 dark:text-slate-200">
            No projects match &ldquo;{searchQuery.trim()}&rdquo;.
          </p>
          <button
            type="button"
            onClick={() => setSearchQuery("")}
            className="glass-btn mt-3 px-3 py-1.5 text-xs font-semibold"
          >
            Clear search
          </button>
        </section>
      ) : (
        <div className="grid gap-4 md:grid-cols-2">
          {filteredProjects.map((project) => {
            const isEditing = editingId === project.id;
            const isOpenInEditor = activeEditorProjectId === project.id;
            const isOpening = openingProjectId === project.id;
            const exportBadge = exportBadgeStyle(project.latest_export_status);
            const zipExportId =
              project.latest_zip_export_id || project.latest_export_id;
            const hasZipReady = Boolean(
              project.latest_export_zip_ready && zipExportId,
            );

            return (
              <article
                key={project.id}
                className="glass-card flex flex-col justify-between gap-4 p-5"
              >
                <div className="space-y-3">
                  <div className="flex items-start justify-between gap-3">
                    <div className="min-w-0 flex-1">
                      {isEditing ? (
                        <div className="space-y-2">
                          <div className="flex items-center gap-2">
                            <input
                              type="text"
                              aria-label={`Rename ${project.name}`}
                              value={renameDraft}
                              onChange={(event) =>
                                setRenameDraft(event.target.value)
                              }
                              onKeyDown={(event) => {
                                if (event.key === "Enter") {
                                  void submitRename(project.id);
                                } else if (event.key === "Escape") {
                                  cancelRename();
                                }
                              }}
                              autoFocus
                              disabled={renameSaving}
                              className="glass-input w-full px-2.5 py-1 text-sm font-semibold"
                            />
                            <button
                              type="button"
                              aria-label="Save project name"
                              onClick={() => void submitRename(project.id)}
                              disabled={renameSaving}
                              className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-emerald-600 text-white hover:bg-emerald-500 disabled:opacity-50"
                            >
                              {renameSaving ? (
                                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                              ) : (
                                <Check className="h-3.5 w-3.5" />
                              )}
                            </button>
                            <button
                              type="button"
                              aria-label="Cancel rename"
                              onClick={cancelRename}
                              disabled={renameSaving}
                              className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-slate-200 bg-white/80 text-slate-600 hover:bg-slate-100 dark:border-white/10 dark:bg-white/5 dark:text-slate-300"
                            >
                              <X className="h-3.5 w-3.5" />
                            </button>
                          </div>
                          {renameError && (
                            <p className="text-xs font-medium text-rose-600 dark:text-rose-400">
                              {renameError}
                            </p>
                          )}
                        </div>
                      ) : (
                        <div className="flex items-center gap-2">
                          <h2 className="truncate text-base font-bold text-slate-900 dark:text-white">
                            {project.name}
                          </h2>
                          {isOpenInEditor && (
                            <span className="rounded-full bg-amber-500/15 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-amber-800 dark:bg-amber-400/15 dark:text-amber-300">
                              Open
                            </span>
                          )}
                        </div>
                      )}

                      <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
                        {formatDateLabel(project.updated_at || project.created_at)}{" "}
                        · {project.format}
                      </p>
                    </div>

                    <div className="flex shrink-0 flex-col items-end gap-1">
                      <span className="inline-flex items-center gap-1 rounded-full bg-slate-900/5 px-2.5 py-0.5 text-xs font-semibold text-slate-700 dark:bg-white/10 dark:text-slate-200">
                        <HardDrive className="h-3 w-3 text-slate-400" />
                        {formatBytes(project.disk_size_bytes)}
                      </span>
                      <span
                        className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${exportBadge.classes}`}
                      >
                        {exportBadge.label}
                      </span>
                    </div>
                  </div>

                  {/* Key metrics grid */}
                  <div className="grid grid-cols-4 gap-2 rounded-xl border border-slate-200/70 bg-white/50 p-2.5 text-center dark:border-white/10 dark:bg-slate-900/40">
                    <div>
                      <p className="text-xs font-bold text-slate-900 dark:text-white">
                        {formatDurationShort(project.duration_sec)}
                      </p>
                      <p className="text-[10px] text-slate-500 dark:text-slate-400">
                        Duration
                      </p>
                    </div>
                    <div>
                      <p className="text-xs font-bold text-slate-900 dark:text-white">
                        {project.scene_count}
                      </p>
                      <p className="text-[10px] text-slate-500 dark:text-slate-400">
                        Clips
                      </p>
                    </div>
                    <div>
                      <p className="inline-flex items-center justify-center gap-0.5 text-xs font-bold text-slate-900 dark:text-white">
                        <Camera className="h-3 w-3 text-sky-500" />
                        {project.real_photo_count}
                      </p>
                      <p className="text-[10px] text-slate-500 dark:text-slate-400">
                        Photos
                      </p>
                    </div>
                    <div>
                      <p
                        className={`text-xs font-bold ${
                          project.needs_review_count > 0
                            ? "text-amber-600 dark:text-amber-300"
                            : "text-slate-900 dark:text-white"
                        }`}
                      >
                        {project.needs_review_count}
                      </p>
                      <p className="text-[10px] text-slate-500 dark:text-slate-400">
                        To review
                      </p>
                    </div>
                  </div>
                </div>

                {/* Card action buttons */}
                <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-200/70 pt-3 dark:border-white/10">
                  <button
                    type="button"
                    onClick={() => onOpenProject(project.id)}
                    disabled={Boolean(openingProjectId)}
                    className="primary-gradient-btn inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-semibold disabled:opacity-60"
                  >
                    {isOpening ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <ExternalLink className="h-3.5 w-3.5" />
                    )}
                    <span>Open in Editor</span>
                  </button>

                  <div className="flex flex-wrap items-center gap-1.5">
                    {hasZipReady && zipExportId && (
                      <a
                        href={getExportZipDownloadUrl(zipExportId)}
                        download
                        className="glass-btn inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-semibold text-emerald-700 dark:text-emerald-300"
                      >
                        <Download className="h-3.5 w-3.5" />
                        <span>Download ZIP</span>
                      </a>
                    )}

                    {!isEditing && (
                      <button
                        type="button"
                        onClick={() => startRename(project)}
                        className="glass-btn inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-semibold"
                      >
                        <Pencil className="h-3 w-3" />
                        <span>Rename</span>
                      </button>
                    )}

                    <button
                      type="button"
                      onClick={() => openDeleteModal(project)}
                      className="inline-flex items-center gap-1 rounded-xl border border-rose-500/30 bg-rose-500/10 px-2.5 py-1.5 text-xs font-semibold text-rose-700 transition hover:bg-rose-500/20 dark:border-rose-400/30 dark:text-rose-300"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                      <span>Delete</span>
                    </button>
                  </div>
                </div>
              </article>
            );
          })}
        </div>
      )}

      {/* Permanent delete confirmation modal */}
      {deleteTarget && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/60 p-4 backdrop-blur-sm"
          role="dialog"
          aria-modal="true"
          aria-labelledby="delete-project-title"
        >
          <div className="glass-card w-full max-w-md space-y-4 p-6 shadow-2xl">
            <div className="flex items-start gap-3">
              <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-rose-500/15 text-rose-600 dark:text-rose-300">
                <AlertTriangle className="h-5 w-5" />
              </div>
              <div>
                <h2
                  id="delete-project-title"
                  className="text-base font-bold text-slate-900 dark:text-white"
                >
                  Permanently delete &ldquo;{deleteTarget.name}&rdquo;?
                </h2>
                <p className="mt-1 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
                  This permanently deletes the project timeline, uploaded audio,
                  job history,{" "}
                  <strong>
                    {deleteTarget.export_count} linked{" "}
                    {deleteTarget.export_count === 1 ? "export" : "exports"}
                  </strong>
                  , and frees{" "}
                  <strong>{formatBytes(deleteTarget.disk_size_bytes)}</strong>{" "}
                  from your computer. This cannot be undone.
                </p>
              </div>
            </div>

            {deleteError && (
              <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-700 dark:text-rose-200">
                {deleteError}
              </div>
            )}

            <div className="flex items-center justify-end gap-2 pt-1">
              <button
                type="button"
                onClick={closeDeleteModal}
                disabled={deleting}
                className="glass-btn px-4 py-2 text-xs font-semibold"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={() => void confirmDelete()}
                disabled={deleting}
                className="inline-flex items-center gap-1.5 rounded-xl bg-rose-600 px-4 py-2 text-xs font-semibold text-white shadow-sm transition hover:bg-rose-500 disabled:opacity-60"
              >
                {deleting && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                <span>Delete permanently</span>
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
