import type { GpuReading, Job, JobDraft, JobEvent, MetricPoint, Prediction } from "./types";

async function json<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    ...init,
  });
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = (await response.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      /* the body was not JSON */
    }
    throw new Error(detail);
  }
  return response.json() as Promise<T>;
}

export const fetchJobs = () => json<Job[]>("/api/jobs");
export const fetchJob = (id: string) => json<Job>(`/api/jobs/${id}`);
export const fetchMetrics = (id: string) => json<MetricPoint[]>(`/api/jobs/${id}/metrics`);
export const fetchEvents = (id: string) => json<JobEvent[]>(`/api/jobs/${id}/events`);
export const fetchPredictions = (id: string) => json<Prediction[]>(`/api/jobs/${id}/predictions`);
export const fetchGpu = () => json<GpuReading>("/api/gpu");

export const createJob = (draft: JobDraft) =>
  json<Job>("/api/jobs", { method: "POST", body: JSON.stringify(draft) });

export type JobAction = "pause" | "resume" | "cancel" | "retry" | "priority" | "move";

export const postAction = (id: string, action: JobAction, body?: object) =>
  json<Job>(`/api/jobs/${id}/${action}`, { method: "POST", body: JSON.stringify(body ?? {}) });

export function pauseLabel(job: Job, pending = false): string {
  const pausing = pending || (job.status === "running" && job.pause_requested);
  if (!pausing) return "Pause";
  if (job.model === "seg" && !job.simulated) return "Pausing after epoch…";
  return "Pausing…";
}

export function cancelLabel(job: Job, pending = false): string {
  if (pending || (job.status === "running" && job.cancel_requested)) return "Cancelling…";
  return "Cancel";
}

export function formatEta(seconds: number | null): string {
  if (seconds == null || !Number.isFinite(seconds)) return "—";
  const s = Math.max(0, Math.round(seconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  if (h > 0) return `${h}h ${m}m`;
  if (m > 0) return `${m}m ${rem}s`;
  return `${rem}s`;
}

export function formatWhen(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return new Intl.DateTimeFormat("en-GB", {
    timeZone: "Asia/Tehran",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  }).format(date);
}
