export function FoxetLogo() {
  return (
    <div className="flex items-center gap-2.5">
      <svg
        width="34"
        height="34"
        viewBox="0 0 36 36"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
        aria-hidden="true"
        className="shrink-0 drop-shadow-sm"
      >
        <defs>
          <linearGradient id="foxetGrad" x1="4" y1="4" x2="32" y2="32" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#F59E0B" />
            <stop offset="100%" stopColor="#F43F5E" />
          </linearGradient>
        </defs>
        <rect x="2" y="2" width="32" height="32" rx="10" fill="url(#foxetGrad)" />
        <path
          d="M10 11L15 15.5H21L26 11L27 20.5L18 27.5L9 20.5L10 11Z"
          fill="white"
          fillOpacity="0.95"
        />
        <path d="M15.5 18.5L21 21.2L15.5 23.8V18.5Z" fill="#0F172A" fillOpacity="0.82" />
      </svg>
      <div>
        <span className="block text-base font-bold tracking-tight text-slate-900 dark:text-white">
          Foxet
        </span>
        <span className="block text-[10px] font-medium uppercase tracking-widest text-slate-500 dark:text-slate-400">
          B-Roll Studio
        </span>
      </div>
    </div>
  );
}
