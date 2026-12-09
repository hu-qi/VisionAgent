// Types mirroring crates/api/openapi.json (single contract source).
export interface Dataset {
  dataset_id: number;
  name: string;
  classes: string[];
  train_images: number;
  val_images: number;
  created_at_ms: number;
}

export interface ImageCreate {
  name: string;
  split?: "train" | "val";
  image_base64: string;
  label?: string;
}

export interface Task {
  task_id: number;
  kind: string;
  status: "queued" | "running" | "succeeded" | "failed" | "cancelled";
  attempts: number;
  payload: unknown;
  result: unknown;
  error: string | null;
}

export interface Model {
  model_id: number;
  dataset_id: number;
  name: string;
  classes: string[];
  artifact_dir: string;
  metrics: { map50?: number } | null;
  created_at_ms: number;
}

export interface Deployment {
  deployment_id: number;
  model_id: number;
  target: "local" | "edge";
  endpoint: string;
  status: string;
}

export interface Detection {
  class_id: number;
  class_name: string;
  confidence: number;
  bbox: [number, number, number, number];
}

export interface TaskAccepted {
  task_id: number;
  kind: string;
  created: boolean;
  idempotent_replay: boolean;
}