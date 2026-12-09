import { useEffect, useState } from "react";
import { api, waitForTask } from "../api";
import type { Dataset, Model } from "../types";

export default function TrainPage(props: { dataset: Dataset | null }) {
  const [epochs, setEpochs] = useState(400);
  const [status, setStatus] = useState<string>("idle");
  const [map50, setMap50] = useState<number | null>(null);
  const [models, setModels] = useState<Model[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!props.dataset) {
      setModels([]);
      return;
    }
    void api.listModels(props.dataset.dataset_id).then(setModels);
  }, [props.dataset, status]);

  async function start() {
    if (!props.dataset) {
      return;
    }
    setError(null);
    setMap50(null);
    try {
      const accepted = await api.train(props.dataset.dataset_id, epochs);
      setStatus(`queued #${accepted.task_id}`);
      const task = await waitForTask(accepted.task_id, 180_000);
      setStatus(task.status);
      if (task.status === "failed") {
        setError(task.error ?? "训练失败");
        return;
      }
      const result = task.result as { model_id?: number; metrics?: { map50?: number } };
      setMap50(result?.metrics?.map50 ?? null);
      if (result?.model_id) {
        await api.evaluate(result.model_id, props.dataset.dataset_id);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  return (
    <section className="panel">
      <h2>训练</h2>
      {!props.dataset && <p className="hint">请先选择数据集。</p>}
      <div className="row">
        <label>
          epochs{" "}
          <input
            type="number"
            min={1}
            max={20000}
            value={epochs}
            onChange={(e) => setEpochs(Number(e.target.value))}
          />
        </label>
        <button onClick={start} disabled={!props.dataset}>
          开始训练
        </button>
        <span className="hint">任务状态：{status}</span>
        {map50 !== null && <span className="ok-text">mAP@0.5 = {map50}</span>}
      </div>
      {error && <p className="error">{error}</p>}
      <h3>模型</h3>
      <table>
        <thead>
          <tr>
            <th>ID</th>
            <th>名称</th>
            <th>mAP@0.5</th>
            <th>产物目录</th>
          </tr>
        </thead>
        <tbody>
          {models.map((m) => (
            <tr key={m.model_id}>
              <td>{m.model_id}</td>
              <td>{m.name}</td>
              <td>{m.metrics?.map50 ?? "-"}</td>
              <td>
                <code>{m.artifact_dir}</code>
              </td>
            </tr>
          ))}
          {models.length === 0 && (
            <tr>
              <td colSpan={4}>暂无模型</td>
            </tr>
          )}
        </tbody>
      </table>
    </section>
  );
}