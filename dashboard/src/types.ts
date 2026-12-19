export type JobStatus = "queued" | "running" | "paused" | "cancelled" | "completed" | "failed";
export type RecordKind = "simulated" | "synthetic" | "measured";

export interface Job {
  id: string;
  name: string;
  model: "volume" | "seg";
  job_type: "from_scratch" | "finetune" | "simulated";
  status: JobStatus;
  phase: string;
  priority: number;
  position: number;
  seed: number;
  dataset_label: string;
  split_label: string;
  simulated: boolean;
  synthetic: boolean;
  record: RecordKind;
  epoch: number;
  epochs_planned: number;
  step: number;
  steps_planned: number;
  samples_seen: number;
  samples_planned: number;
  unique_dishes_seen: number;
  unique_dishes_total: number;
  dataset_coverage_ratio: number;
  pct_complete: number;
  eta_sec: number | null;
  progress_note: string;
  progress_basis: string;
  samples_seen_meaning: string;
  final_loss: number | null;
  final_mae_ml: number | null;
  error: string | null;
  pause_requested: boolean;
  cancel_requested: boolean;
  last_checkpoint: string | null;
  created_at: string;
  updated_at: string;
}

export interface JobEvent {
  id: number;
  job_id: string;
  ts: string;
  level: string;
  kind: string;
  message: string;
  payload: unknown;
}

export interface MetricPoint {
  ts: string;
  epoch: number;
  step: number;
  split: string;
  name: string;
  value: number;
  unit: string;
  simulated: boolean;
}

export interface Prediction {
  id: number;
  job_id: string;
  dish_id: string;
  food_class: string;
  gt_volume_ml: number;
  pred_volume_ml: number;
  n_views: number;
  image_name: string | null;
  image_url: string | null;
  simulated: boolean;
  overlay: {
    plate: { cx: number; cy: number; rx: number; ry: number };
    food: { cx: number; cy: number; rx: number; ry: number };
  };
}

export interface GpuReading {
  available: boolean;
  reason: string | null;
  name: string | null;
  utilization_pct: number | null;
  memory_used_mib: number | null;
  memory_total_mib: number | null;
  temperature_c: number | null;
}

export interface JobDraft {
  name: string;
  model: "volume" | "seg";
  job_type: "from_scratch" | "finetune" | "simulated";
  dataset_label: "simulated" | "synthetic" | "manifest";
  priority: number;
  seed: number;
  epochs: number;
  batch_size: number;
  lr: number;
  confirm_real: boolean;
  manifest: string | null;
  yolo_data: string | null;
  init_checkpoint: string | null;
  sim: Record<string, number>;
  synthetic: Record<string, number | boolean>;
  overrides: Record<string, string>;
}
