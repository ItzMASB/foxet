import { useEffect, useState } from "react";

export function computeAnchoredEta(
  etaSeconds: number | null | undefined,
  receivedAtMs: number | null,
  nowMs: number = Date.now(),
): number | null {
  if (
    etaSeconds === null ||
    etaSeconds === undefined ||
    !Number.isFinite(etaSeconds) ||
    receivedAtMs === null
  ) {
    return null;
  }
  const elapsedSinceAnchorSec = Math.max(0, (nowMs - receivedAtMs) / 1000);
  return Math.max(0, Math.round(etaSeconds - elapsedSinceAnchorSec));
}

export function useSmoothEta(
  etaSeconds: number | null | undefined,
  receivedAtMs: number | null,
  active: boolean,
): number | null {
  const [nowMs, setNowMs] = useState<number>(() => Date.now());

  useEffect(() => {
    setNowMs(Date.now());
    if (!active || etaSeconds === null || etaSeconds === undefined || receivedAtMs === null) {
      return;
    }
    const timer = window.setInterval(() => {
      setNowMs(Date.now());
    }, 1000);
    return () => {
      window.clearInterval(timer);
    };
  }, [active, etaSeconds, receivedAtMs]);

  if (!active) {
    return etaSeconds === null || etaSeconds === undefined || !Number.isFinite(etaSeconds)
      ? null
      : Math.max(0, Math.round(etaSeconds));
  }

  return computeAnchoredEta(etaSeconds, receivedAtMs, nowMs);
}
