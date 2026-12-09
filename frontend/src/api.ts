import type {
  Dataset,
  Deployment,
  Detection,
  ImageCreate,
  Model,
  Task,
  TaskAccepted,
} from "./types";

const BASE = import.meta.env.VITE_API_BASE ?? "";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    headers: { "content-type": "application/json", ...(init?.headers ?? {}) },
    ...init,
  });
  const text = await res.text();
  const body = text ? JSON.parse(text) : {};
  if (!res.ok) {
    const message = body?.error?.message ?? `${res.status} ${res.statusText}`;
    throw new Error(message);
  }
  return body as T;
}

export const api = {
  health: () => request<{ status: string; version: string }>("/healthz"),
  listDatasets: () => request<{ datasets: Dataset[] }>("/api/datasets").then((r) => r.datasets),
  createDataset: (name: string, classes: string[]) =>
    request<Dataset>("/api/datasets", {
      method: "POST",
      body: JSON.stringify({ name, classes }),
    }),
  addImage: (datasetId: number, payload: ImageCreate) =>
    request<{ image_id: number; objects: number }>(`/api/datasets/${datasetId}/images`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  train: (datasetId: number, epochs: number, name?: string) =>
    request<TaskAccepted>("/api/train", {
      method: "POST",
      body: JSON.stringify({ dataset_id: datasetId, epochs, name }),
    }),
  evaluate: (modelId: number, datasetId: number) =>
    request<TaskAccepted>("/api/evaluate", {
      method: "POST",
      body: JSON.stringify({ model_id: modelId, dataset_id: datasetId }),
    }),
  getTask: (taskId: number) => request<Task>(`/api/tasks/${taskId}`),
  listModels: (datasetId?: number) =>
    request<{ models: Model[] }>(
      datasetId ? `/api/models?dataset_id=${datasetId}` : "/api/models",
    ).then((r) => r.models),
  exportModel: (modelId: number) =>
    request<TaskAccepted>(`/api/models/${modelId}/export`, { method: "POST" }),
  deploy: (modelId: number, target: "local" | "edge" = "local") =>
    request<TaskAccepted>("/api/deployments", {
      method: "POST",
      body: JSON.stringify({ model_id: modelId, target }),
    }),
  listDeployments: () =>
    request<{ deployments: Deployment[] }>("/api/deployments").then((r) => r.deployments),
  detect: (modelId: number, imageBase64: string, confThreshold = 0.3) =>
    request<{ detections: Detection[]; count: number }>("/v1/detect", {
      method: "POST",
      body: JSON.stringify({
        model_id: modelId,
        image_base64: imageBase64,
        conf_threshold: confThreshold,
      }),
    }),
};

export async function waitForTask(taskId: number, timeoutMs = 60_000): Promise<Task> {
  const started = Date.now();
  for (;;) {
    const task = await api.getTask(taskId);
    if (task.status === "succeeded" || task.status === "failed" || task.status === "cancelled") {
      return task;
    }
    if (Date.now() - started > timeoutMs) {
      throw new Error(`task ${taskId} did not finish within ${timeoutMs}ms`);
    }
    await new Promise((r) => setTimeout(r, 300));
  }
}

export function fileToBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const result = String(reader.result ?? "");
      resolve(result.includes(",") ? result.split(",")[1] : result);
    };
    reader.onerror = () => reject(reader.error ?? new Error("file read failed"));
    reader.readAsDataURL(file);
  });
}