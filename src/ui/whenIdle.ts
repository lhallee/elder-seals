/** Runs `job` once the page has a quiet moment, and returns what calls it off. Safari has no idle callback, so it waits a beat instead. */
export function whenIdle(job: () => void): () => void {
  if (typeof window.requestIdleCallback === 'function') {
    const id = window.requestIdleCallback(job, { timeout: 2000 });
    return () => window.cancelIdleCallback(id);
  }
  const timer = setTimeout(job, 300);
  return () => clearTimeout(timer);
}
