import { CheckCircle2, AlertCircle, Info, X } from "lucide-react";

export interface ToastMessage {
  message: string;
  tone?: "info" | "success" | "error";
}

interface ToastProps {
  toast: ToastMessage | null;
  onDismiss: () => void;
}

export function Toast({ toast, onDismiss }: ToastProps) {
  if (!toast) {
    return null;
  }

  const tone = toast.tone ?? "info";
  const Icon =
    tone === "success" ? CheckCircle2 : tone === "error" ? AlertCircle : Info;

  return (
    <div
      role="status"
      aria-live="polite"
      className="fixed bottom-5 right-5 z-50 flex max-w-sm items-center gap-2.5 rounded-xl border border-slate-200 bg-white/95 px-4 py-3 text-sm font-medium text-slate-900 shadow-lg backdrop-blur-xl dark:border-white/15 dark:bg-slate-900/95 dark:text-slate-100"
    >
      <Icon
        className={`h-4 w-4 shrink-0 ${
          tone === "success"
            ? "text-emerald-500"
            : tone === "error"
              ? "text-rose-500"
              : "text-amber-500"
        }`}
      />
      <span className="flex-1 text-xs">{toast.message}</span>
      <button
        type="button"
        onClick={onDismiss}
        aria-label="Dismiss notification"
        className="rounded p-0.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700 dark:hover:bg-white/10 dark:hover:text-white"
      >
        <X className="h-3.5 w-3.5" />
      </button>
    </div>
  );
}
