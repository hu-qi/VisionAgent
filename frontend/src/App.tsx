import { useCallback, useEffect, useState } from "react";
import { api } from "./api";
import type { Dataset } from "./types";
import DatasetsPage from "./pages/DatasetsPage";
import AnnotationsPage from "./pages/AnnotationsPage";
import TrainPage from "./pages/TrainPage";
import ModelsPage from "./pages/ModelsPage";

type Tab = "datasets" | "annotations" | "train" | "models";

const TABS: { key: Tab; label: string }[] = [
  { key: "datasets", label: "数据集" },
  { key: "annotations", label: "标注" },
  { key: "train", label: "训练" },
  { key: "models", label: "模型与部署" },
];

export default function App() {
  const [tab, setTab] = useState<Tab>("datasets");
  const [health, setHealth] = useState<string>("checking");
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [active, setActive] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const h = await api.health();
      setHealth(`${h.status} · v${h.version}`);
      const list = await api.listDatasets();
      setDatasets(list);
      setActive((prev) => prev ?? list[0]?.dataset_id ?? null);
    } catch (e) {
      setHealth("unreachable");
      setError(e instanceof Error ? e.message : String(e));
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const activeDataset = datasets.find((d) => d.dataset_id === active) ?? null;

  return (
    <div className="shell">
      <header>
        <h1>VisionAgent</h1>
        <span className={`badge ${health.startsWith("ok") ? "ok" : "bad"}`}>{health}</span>
        <nav>
          {TABS.map((t) => (
            <button key={t.key} className={tab === t.key ? "active" : ""} onClick={() => setTab(t.key)}>
              {t.label}
            </button>
          ))}
        </nav>
      </header>
      {error && <p className="error">{error}</p>}
      <main>
        {tab === "datasets" && (
          <DatasetsPage datasets={datasets} active={active} onSelect={setActive} onChange={refresh} />
        )}
        {tab === "annotations" && <AnnotationsPage dataset={activeDataset} onChange={refresh} />}
        {tab === "train" && <TrainPage dataset={activeDataset} />}
        {tab === "models" && <ModelsPage dataset={activeDataset} />}
      </main>
      <footer>
        <small>契约：<code>/openapi.json</code> · 推理运行时：portable ONNX graph</small>
      </footer>
    </div>
  );
}