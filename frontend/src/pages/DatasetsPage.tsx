import { useState } from "react";
import { api } from "../api";
import type { Dataset } from "../types";

export default function DatasetsPage(props: {
  datasets: Dataset[];
  active: number | null;
  onSelect: (id: number) => void;
  onChange: () => void;
}) {
  const [name, setName] = useState("toy-detect");
  const [classes, setClasses] = useState("red, green, blue");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function create() {
    setBusy(true);
    setError(null);
    try {
      const parsed = classes
        .split(",")
        .map((c) => c.trim())
        .filter(Boolean);
      await api.createDataset(name, parsed);
      props.onChange();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="panel">
      <h2>数据集</h2>
      <div className="row">
        <input value={name} onChange={(e) => setName(e.target.value)} placeholder="数据集名称" />
        <input value={classes} onChange={(e) => setClasses(e.target.value)} placeholder="类别（逗号分隔）" />
        <button disabled={busy} onClick={create}>
          创建
        </button>
      </div>
      {error && <p className="error">{error}</p>}
      <table>
        <thead>
          <tr>
            <th>ID</th>
            <th>名称</th>
            <th>类别</th>
            <th>train</th>
            <th>val</th>
            <th />
          </tr>
        </thead>
        <tbody>
          {props.datasets.map((d) => (
            <tr key={d.dataset_id} className={props.active === d.dataset_id ? "selected" : ""}>
              <td>{d.dataset_id}</td>
              <td>{d.name}</td>
              <td>{d.classes.join(", ")}</td>
              <td>{d.train_images}</td>
              <td>{d.val_images}</td>
              <td>
                <button onClick={() => props.onSelect(d.dataset_id)}>选择</button>
              </td>
            </tr>
          ))}
          {props.datasets.length === 0 && (
            <tr>
              <td colSpan={6}>暂无数据集</td>
            </tr>
          )}
        </tbody>
      </table>
    </section>
  );
}