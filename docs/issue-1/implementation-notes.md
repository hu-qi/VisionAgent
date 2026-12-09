# Issue #1 实现说明（P0–P6 落地与取舍）

本文件记录实现相对 Spec 的**有意取舍**，便于 QA 逐条取证时区分「未实现」与「按工程约束替换实现」。

## 阶段对照

| 阶段 | 落点 | 验证入口 |
|------|------|----------|
| P0 骨架 | `Cargo.toml` workspace + 6 crates；SQLite 迁移（`crates/storage`）；`crates/api/openapi.json`；`frontend/` Vite+React+TS | `cargo build --release`、`GET /healthz`、`GET /openapi.json`、`npm run build` |
| P1 数据域 | `crates/domain`（BBox/YOLO 解析、YOLO↔COCO、`PathGuard` 越界防护）；`/api/datasets*` | `cargo test -p visionagent-domain`、e2e 上传 |
| P2 训练与评估 | `crates/tasks`（队列/执行器/状态机）+ `inference::model`（TinyDetector）+ `inference::eval`（mAP@0.5） | `cargo test -p visionagent-tasks`、e2e train/evaluate |
| P3 部署与推理 | `inference::onnx`（ONNX ModelProto 导出）、`/v1/detect`、`/api/deployments*`、Docker/compose/systemd | e2e export/deploy/detect、`scripts/verify_onnx.py` |
| P4 边缘部署 | `deploy/edge/build_aarch64.sh`（交叉编译 + 运行包 + MANIFEST + sha256）、`run.sh`/`verify.sh` | `bash deploy/edge/build_aarch64.sh` → `dist/build-report.json` |
| P5 华为云 | `crates/integrations`（DevKit/ModelArts/IoTDA 适配器状态、AK/SK 环境变量、HMAC-SHA256 签名、脱敏摘要） | `cargo test -p visionagent-integrations`、`bash scripts/smoke_no_cloud.sh` |
| P6 迭代闭环 | `tasks::iterate_dataset`（回流入库 → 阈值触发再训练 → 基线比对 → 达标才重新部署） | `bash scripts/e2e_iterate.sh` → `iterate-report.json` |

## 取舍 1：SQLite 驱动用 rusqlite（bundled），不是 `sqlx`

Spec 方案段写作「SQLite(sqlx)」。实现采用 `rusqlite`（bundled SQLite 3）并以单连接 + Mutex 串行化，
由执行器（单 worker）保证写序列。原因：aarch64 交叉编译时 bundled 版只需 C 编译器即可静态带入，
避免 `sqlx` 的宏/异步连接池在交叉目标上的额外构建面；对 API 语义（事务、唯一约束、幂等键）无影响。
迁移 SQL 见 `crates/storage/src/lib.rs::migrate`。

## 取舍 2：默认推理运行时是「便携 ONNX 图运行时」，ONNX Runtime 为可选

Spec 选定 ONNX Runtime（`ort`）。本环境无法保证在 aarch64 目标上取得 ORT 预编译原生库，因此：

- **导出侧完全按 ONNX 规范**产出 `model.onnx`（protobuf ModelProto，opset 13，图见 README），
  由 `scripts/verify_onnx.py` 离线解析字段校验（无需安装 onnx 包）。
- **执行侧**（`inference::model`）在纯 Rust 中实现**同一张图**的等价计算
  （AveragePool→Transpose→Reshape→MatMul→Add→Sigmoid；ReduceMean 尺寸头）。
- 边缘包内说明：需要在板端用 ONNX Runtime 加载同构图的场景，`model.onnx` 可直接使用，
  接口与 `weights.json` 路径解耦（`artifact_dir` 下两者共存）。

即：**ONNX 产物是真实可校验的**，只是默认执行后端是等价便携实现，避免引入不可交叉编译的原生库。
若要切换为 ORT：新增一个 `Runtime` trait 实现读取 `model.onnx`，API 层无需改动。

## 取舍 3：参考检测模型是极简 anchor-free 检测器

原项目的 YOLO 训练是外部依赖（Ultralytics/PyTorch），不能在纯 Rust + 离线环境复现。首期以
12×12 cell heatmap + 全局尺寸头的极简检测器（数百参数、确定性种子、CPU 秒级）作为**参考检测链路**，
目的是让「数据集→训练→评估→导出→部署→迭代」整条链路真实可跑、指标真实可复算。
真实 YOLO 权重接入属于后续阶段（`tasks` 层已把模型加载收敛在 `TinyDetector::load`，替换为 ORT 后端即可）。

## 取舍 4：边缘实机推理

`build_aarch64.sh` 在本 runtime 真实交叉编译并验证二进制为 ARM aarch64（`file` 校验、sha256、MANIFEST），
`verify.sh` 可在板端完成启动冒烟。**RK3588 / OrangePi 实机日志需要设备环境**（本 runtime 无板卡），
属环境不满足的 unobserved 项，交付物已提供可直接在板端执行的 `verify.sh`。

## 取舍 5：媒体与标签路径按 split 隔离

`labels/<stem>.txt` 会让 `train/frame.ppm` 与 `val/frame.ppm` 共享同一个标签文件，且同名不同扩展
（`a.png`/`a.ppm`）在同一 split 内也会互相覆盖；入库时还会因为 `images/<name>` 相同而直接 409。
现统一由 `Split::image_rel` / `Split::label_rel`（`crates/domain/src/dataset.rs`）生成：

- 媒体：`images/<split>/<name>`
- 标签：`labels/<split>/<name>.txt`（以完整文件名为键，不是 stem）

三条入库路径（`POST /api/datasets/{id}/images`、回流 `reflow`、`POST /api/datasets/{id}/import`）共用该规则，
与 `data_yaml` 已声明的 `images/train`、`images/val` 目录一致。COCO 导入改为**按图片聚合**全部标注后一次落盘，
不再每写一条标注就覆盖前一条；`file_name` 若为 `images/val/a.ppm` 形式则自动归入对应 split。
回归用例：`crates/api/tests/http_smoke.rs::same_file_name_in_different_splits_keeps_separate_labels`。

## 取舍 6：OpenAPI 响应契约是「可自检」的

原 `crates/api/openapi.json` 只有 200/4xx 的 description，没有 `content.schema`，不构成契约。
现每条路径的成功响应都带 `application/json` schema，错误响应复用 `components.responses` 的
`BadRequest` / `NotFound` 与统一 `Error` 信封（`{error:{code,message}}`）。
`crates/api/tests/openapi_contract.rs` 断言：路由表与文档路径一一对应、每个操作有 2xx + JSON schema、
所有 `$ref` 可解析、声明的 schema 均被引用——文档漂移会直接让测试失败。

## 验收命令与产物

| 命令 | 产物 |
|------|------|
| `cargo build --release` | `target/release/visionagent-api` |
| `cargo test --workspace` | 测试报告（stdout） |
| `bash scripts/e2e_detect.sh` | `e2e-report.json`（含 checks/onnx 解析/推理样本） |
| `bash scripts/e2e_iterate.sh` | `iterate-report.json`（含 baseline/candidate/delta） |
| `bash scripts/smoke_no_cloud.sh` | 缺省/已配置两态冒烟结论 |
| `bash deploy/edge/build_aarch64.sh` | `dist/visionagent-aarch64-<ver>.tar.gz`、`.sha256`、`dist/build-report.json` |
| `cd frontend && npm ci && npm run build` | `frontend/dist/` |