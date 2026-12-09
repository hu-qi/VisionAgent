import { useState } from "react";
import { api, fileToBase64 } from "../api";
import type { Dataset } from "../types";

export default function AnnotationsPage(props: { dataset: Dataset | null; onChange: () => void }) {
  const [file, setFile] = useState<File | null>(null);
  const [split, setSplit] = useState<"train" | "val">("train");
  const [label, setLabel] = useState("0 0.5 0.5 0.25 0.25");
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function upload() {
    if (!props.dataset) {
      setError("请先选择数据集");
      return;
    }
    if (!file) {
      setError("请选择图片（PNG 或二进制 PPM）");
      return;
    }
    try {
      const image_base64 = await fileToBase64(file);
      const res = await api.addImage(props.dataset.dataset_id, {
        name: file.name,
        split,
        image_base64,
        label,
      });
      setMessage(`已写入 #${res.image_id}（${res.objects} 个目标）`);
      setError(null);
      props.onChange();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  return (
    <section className="panel">
      <h2>标注导入</h2>
      {!props.dataset && <p className="hint">先在「数据集」选择或创建一个数据集。</p>}
      <div className="row">
        <input
          type="file"
          accept=".png,.ppm"
          onChange={(e) => setFile(e.target.files?.[0] ?? null)}
        />
        <select value={split} onChange={(e) => setSplit(e.target.value as "train" | "val")}>
          <option value="train">train</option>
          <option value="val">val</option>
        </select>
      </div>
      <textarea
        rows={5}
        value={label}
        onChange={(e) => setLabel(e.target.value)}
        placeholder="每行：class cx cy w h（归一化）"
      />
      <div className="row">
        <button onClick={upload} disabled={!props.dataset}>
          导入
        </button>
        {message && <span className="ok-text">{message}</span>}
      </div>
      {error && <p className="error">{error}</p>}
      <p className="hint">
        类别顺序与数据集 classes 一致；越界路径、非法框尺寸与非 PNG/PPM 文件会被后端拒绝。
      </p>
    </section>
  );
}