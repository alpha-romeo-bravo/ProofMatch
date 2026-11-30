import { useEffect, useState } from "react";

/** Calls `callback` once after `ms` milliseconds. The returned function cancels it. */
export function afterDelay(ms: number, callback: () => void): () => void {
  const timer = setTimeout(callback, ms);
  return () => clearTimeout(timer);
}

/**
 * Whether `active` has held for `ms` milliseconds. It turns false the moment
 * `active` does, and a fresh wait starts the next time it turns true, so a
 * placeholder never flashes for a reply that comes quickly.
 */
export function useAfterDelay(active: boolean, ms: number): boolean {
  const [elapsed, setElapsed] = useState(false);

  useEffect(() => {
    if (!active) return;
    const cancel = afterDelay(ms, () => setElapsed(true));
    return () => {
      cancel();
      setElapsed(false);
    };
  }, [active, ms]);

  return active && elapsed;
}
