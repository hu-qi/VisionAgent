# VisionAgent

Rust 后端 + React 前端的视觉检测工作台：把「需求 → 数据集 → 训练 → 评估 → 导出 ONNX → 部署 → 迭代」做成一条可复现、可验收的闭环。前端沿用 React/TypeScript（仅替换 API 客户端），后端以 Rust 重写；华为云 DevKit / ModelArts / IoTDA 为可选增强，缺省配置下本地链路完整可用。

## 目录

```
crates/
  domain/        领域模型：数据集、标注、YOLO<->COCO 交换、受管路径边界、任务状态机
  storage/       SQLite（rusqlite, bundled）持久化：datasets/images/models/deployments/tasks/events
  inference/     图像解码（PNG/PPM）、特征、TinyDetector、mAP@0.5 评估、ONNX 导出
  tasks/         本地任务队列/执行器 + detect 流水线编排（train/evaluate/export/deploy/iterate）
  integrations/  华为云适配器（DevKit -> ModelArts 训练 -> ModelArts 推理 -> IoTDA），可插拔
  api/           axum HTTP 服务、/openapi.json 契约、/healthz、/v1/detect
frontend/        React + TypeScript + Vite 前端（数据集/标注/训练/模型与部署）
deploy/          本地容器与 systemd；edge/ 为 aarch64 交叉构建与运行包
scripts/         toy 数据集生成、e2e 驱动（detect / iterate）、ONNX 结构校验、云缺省冒烟
docs/issue-1/    Spec 与实现说明
```

## 快速开始

```bash
cargo build --release
./target/release/visionagent-api          # 默认 0.0.0.0:8080，数据落在 ./var
curl -fsS http://127.0.0.1:8080/healthz
```

前端：

```bash
cd frontend && npm ci && npm run build   # VITE_API_BASE 缺省同源；开发期由 vite 代理 /api
```

## 验收命令

```bash
cargo build --release                      # 构建
cargo test --workspace                     # 单元/集成测试
bash scripts/e2e_detect.sh                 # 数据集->训练->评估->导出 ONNX->部署->推理，产出 e2e-report.json
bash scripts/e2e_iterate.sh                # 数据回流->自动再训练->评估对比->重新部署，产出 iterate-report.json
bash scripts/smoke_no_cloud.sh             # 无华为云凭据时适配器降级、本地不受影响
bash deploy/edge/build_aarch64.sh          # aarch64 边缘运行包，产出 dist/ + build-report.json
```

## 推理模型与 ONNX

首期参考实现是一个 anchor-free 的极简检测器（12x12 cell heatmap + 全局尺寸头），参数只有数百个，CPU 秒级训练，足以把整条链路跑通、可复现、可验收。导出产物是**真实 ONNX ModelProto**（protobuf，opset 13），图结构与便携运行时 1:1：

```
input[1,3,96,96] -> AveragePool(8,8) -> Transpose -> Reshape -> MatMul -> Add -> Sigmoid -> heatmap[1,144,C]
                 -> ReduceMean -> Reshape -> MatMul -> Add -> Sigmoid -> size[1,2]
```

默认构建使用内置便携运行时执行同一张图（无需下载 ONNX Runtime 原生库，x86/aarch64 通用）；边缘板若需 ONNX Runtime，可在同构图上加载 `model.onnx`。详见 `docs/issue-1/implementation-notes.md`。

## 华为云（可选）

凭据只从环境变量读取，永不落库、不回显：

```
HUAWEI_CLOUD_AK / HUAWEI_CLOUD_SK / HUAWEI_CLOUD_REGION
HUAWEI_DEVKIT_ENDPOINT / HUAWEI_MODELARTS_ENDPOINT / HUAWEI_IOTDA_ENDPOINT
```

`/healthz` 与 `/api/runtime` 只返回 `configured/has_ak/has_sk/region` 与各适配器 Ready/Disabled 状态。未配置时全部 Disabled，本地 `local_pipeline_unaffected=true`。