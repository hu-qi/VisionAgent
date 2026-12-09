import { useEffect, useState } from "react";
import { api, waitForTask } from "../api";
import type { Dataset, Detection, Model } from "../types";

export default function ModelsPage(props: { dataset: Dataset | null }) {
  const [models, setModels] = useState<Model[]>([]);
  const [log, setLog] = useState<string[]>([]);
  const [detections, setDetections] = useState<Detection[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    void api.listModels(props.dataset?.dataset_id).then(setModels);
  }, [props.dataset]);

  function say(line: string) {
    setLog((prev) => [`${new Date().toLocaleTimeString()} ${line}`, ...prev].slice(0, 10));
  }

  async function exportOnnx(m: Model) {
    try {
      const accepted = await api.exportModel(m.model_id);
      const task = await waitForTask(accepted.task_id, 60_000);
      say(task.status === "succeeded" ? `ONNX 导出完成 model#${m.model_id}` : `导出失败：${task.error}`);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  async function deploy(m: Model, target: "local" | "edge") {
    try {
      const accepted = await api.deploy(m.model_id, target);
      const task = await waitForTask(accepted.task_id, 60_000);
      const result = task.result as { endpoint?: string; deployment_id?: number };
      say(
        task.status === "succeeded"
          ? `部署成功 #${result?.deployment_id} → ${result?.endpoint}`
          : `部署失败：${task.error}`,
      );
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  async function detect(m: Model, file: File) {
    try {
      const buf = await file.arrayBuffer();
      const b64 = btoa(String.fromCharCode(...new Uint8Array(buf)));
      const res = await api.detect(m.model_id, b64);
      setDetections(res.detections);
      say(`推理返回 ${res.count} 个检测框`);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  return (
    <section className="panel">
      <h2>模型与部署</h2>
      {error && <p className="error">{error}</p>}
      <table>
        <thead>
          <tr>
            <th>ID</th>
            <th>名称</th>
            <th>mAP@0.5</th>
            <th>操作</th>
          </tr>
        </thead>
        <tbody>
          {models.map((m) => (
            <tr key={m.model_id}>
              <td>{m.model_id}</td>
              <td>{m.name}</td>
              <td>{m.metrics?.map50 ?? "-"}</td>
              <td className="row">
                <button onClick={() => exportOnnx(m)}>导出 ONNX</button>
                <button onClick={() => deploy(m, "local")}>部署 local</button>
                <button onClick={() => deploy(m, "edge")}>部署 edge</button>
                <input
                  type="file"
                  accept=".png,.ppm"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) void detect(m, f);
                  }}
                />
              </td>
            </tr>
          ))}
          {models.length === 0 && (
            <tr>
              <td colSpan={4}>暂无模型，请先在「训练」页训练。</td>
            </tr>
          )}
        </tbody>
      </table>
      {detections.length > 0 && (
        <>
          <h3>推理结果</h3>
          <pre>{JSON.stringify(detections, null, 2)}</pre>
        </>
      )}
      {log.length > 0 && (
        <>
          <h3>操作日志</h3>
          <ul className="log">
            {log.map((l) => (
              <li key={l}>{l}</li>
            ))}
          </ul>
        </>
      )}
    </section>
  );
}