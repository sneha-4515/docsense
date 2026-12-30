import { useState } from "react";
/** Tiny async-state helper: run(fn) -> {data, loading, error} */
export function useRun<T>() {
  const [data, setData] = useState<T | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  async function run(fn: () => Promise<T>) {
    setLoading(true); setError("");
    try { setData(await fn()); } catch (e: any) { setError(e.message ?? String(e)); setData(null); } finally { setLoading(false); }
  }
  return { data, loading, error, run };
}
