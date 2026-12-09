# Spec: Issue #1 — 产品定位及详细 PRD 梳理（Rust 重构 + 模型部署闭环）

> 来源：Issue #1（hu-qi/VisionAgent）Spec 评论（2026-12-09）。本文件是仓库内的可版本化副本，与 Issue 评论一致。
> 开发基线分支：**main**（仓库起点为绿地，仅 README/LICENSE，@bf5f4be）

## Objective

- **构建什么**：以 Rust 后端为核心重构 YoloWebAgentStarter，保留并优化现有 React/TypeScript 前端直连新后端 API；补齐模型部署能力，跑通「需求 → 数据集 → 训练 → 评估 → 导出 → 部署 → 迭代」闭环，并把模型部署到边缘设备（RK3588 开发板、OrangePi 5B、OrangePi AI Pro）。
- **为什么**：原项目为 Python(FastAPI) 单用户本地工作台，明确不含部署、云训练与迭代自动化；本次要在 Rust 上重建核心域并补上「模型出得去、边缘跑得起来、数据能回流再训练」的能力。
- **用户是谁**：算法/工程团队（本地标注与训练）、交付团队（边缘设备部署）、运维（云端训练与设备侧接入）。
- **成功标准**：detect 单任务端到端可复现跑通；本地与边缘各一条部署验证路径；数据回流可自动触发再训练并产出可比对的评估报告。

## Scope

### In Scope

- Rust 后端重写核心域：HTTP 服务、领域服务、本地任务队列/执行器、SQLite 持久化、受管文件边界（数据集/标注/模型产物）。
- 前端**保留 React/TypeScript**，改造 API 客户端对接新后端（接口契约以 OpenAPI 为准），不做前端重写。
- 数据集与标注交换：导入、标注（detect 优先）、校验、YOLO/COCO 互转。
- 本地训练队列、原生评估、受管模型产物（best.pt / last.pt / ONNX）。
- 模型导出 → ONNX → 推理服务（本地进程/容器），推理运行时采用 ONNX Runtime。
- 边缘部署封装：aarch64 交叉构建与运行包（RK3588、OrangePi 5B、OrangePi AI Pro）。
- 华为云接入（按优先级）：DevKit 开放平台优先（含 Agent 辅助能力接入）→ ModelArts 训练 → ModelArts 推理 → IoTDA 设备侧接入。已有可用 AK/SK 与目标区域。
- 迭代闭环自动化：数据回流事件触发再训练 → 评估对比 → 重新部署。

### Out of Scope

- 前端技术栈重写（不改用其它框架，不替换构建链）。
- 多人协作/登录/RBAC、Workflow 编排引擎等原项目本就缺失的协作能力。
- 首期不覆盖 segment/OBB/classify 的完整端到端（detect 先跑通）。
- 云端分布式训练调度器自研（复用 ModelArts 作业能力）。

## Technical Approach

### 方案概述

Rust 单进程服务（axum + tokio）承载 HTTP/领域/任务三层，SQLite 持久化，任务执行器以本地队列串行/并发执行训练与导出，推理服务通过 ONNX 图提供图片检测接口；前端沿用 React 仅替换 API 契约；边缘侧输出 aarch64 运行包，云端通过 DevKit/ModelArts/IoTDA 适配器接入（可插拔，本地可独立运行）。

### 实现路径

1. **P0 骨架**：Cargo workspace（`api` / `domain` / `storage` / `tasks` / `inference` / `integrations`），SQLite 迁移，OpenAPI 契约，前端 API 客户端切换与联调基线。
2. **P1 数据域**：数据集/标注/校验/交换（YOLO ↔ COCO），受管文件目录与路径越界防护。
3. **P2 训练与评估**：本地训练队列、任务状态机、日志落盘、原生评估指标（mAP 等）与产物登记。
4. **P3 部署与推理**：ONNX 导出、推理服务（单图/批量、结果结构化返回）、本地进程与容器两种运行方式与健康检查。
5. **P4 边缘部署**：aarch64 交叉编译与运行包（ONNX Runtime 预编译依赖、模型与配置随包）、三款目标设备的启动与验证脚本。
6. **P5 华为云**：DevKit 开放平台适配器 + Agent 辅助能力接入；ModelArts 训练作业提交与产物回取；ModelArts 推理服务；IoTDA 设备接入与模型下发。
7. **P6 迭代闭环**：数据回流入库触发重训练任务，自动跑评估并与基线比对，达标则进入重新部署流程，全过程留状态与产物链。

### 关键设计决策

| 决策 | 选项 | 选择 | 理由 |
|------|------|------|------|
| 重构范围 | 全栈重写 / 仅后端 | 仅后端，前端保留并适配 | 用户确认；降低返工，前端资产可复用 |
| Web 框架 | axum / actix-web / poem | axum | 与 tokio 生态一致，社区活跃 |
| 推理运行时 | ONNX Runtime / TensorRT / TFLite | ONNX Runtime | 用户确认；跨 x86/aarch64 与边缘板卡通用 |
| 部署首要形态 | 本地进程·容器 / 纯云 | 本地进程与容器为主，云为可选增强 | 用户确认；本地必须可独立运行 |
| 云能力优先级 | IoTDA 先 / DevKit 先 | DevKit → ModelArts 训练 → ModelArts 推理 → IoTDA | 用户确认 |
| 迭代触发 | 人工 / 自动 | 自动（数据回流触发），保留人工兜底 | 用户确认需要自动化 |
| 首期任务范围 | 多任务 / detect 单任务 | detect 单任务端到端 | 用户确认，先闭环再扩展 |

## Affected Modules

| 模块 | 改动类型 | 说明 |
|------|---------|------|
| `crates/api` | 新增 | HTTP 路由、鉴权占位、OpenAPI 输出、错误映射 |
| `crates/domain` | 新增 | 数据集/标注/任务/模型/部署领域模型与服务 |
| `crates/storage` | 新增 | SQLite 连接池、迁移、仓储实现 |
| `crates/tasks` | 新增 | 本地任务队列、执行器、状态机与日志 |
| `crates/inference` | 新增 | ONNX 图加载、预处理/后处理、检测接口 |
| `crates/integrations` | 新增 | Huawei Cloud DevKit / ModelArts / IoTDA 适配器（可插拔） |
| `frontend/` | 修改 | 保留 React/TS，替换 API 客户端与类型定义 |
| `deploy/edge/` | 新增 | aarch64 交叉构建、RK3588/OrangePi 运行包与验证脚本 |
| `deploy/` | 新增 | 本地进程与容器编排、健康检查 |

### 依赖关系

`api → domain → storage`；`api → tasks → storage`；`tasks → inference`（导出与推理校验）；`integrations ← domain`（云适配器按接口注入）；`frontend → api`（OpenAPI 契约）。

## Acceptance Criteria

仓库类型：代码类

- [ ] Rust 后端可独立启动并暴露健康检查与 OpenAPI（命令：`cargo build --release && cargo run -p api` 后 `curl -fsS http://localhost:8080/healthz`）。
- [ ] 单元/集成测试通过（命令：`cargo test --workspace`），新增测试覆盖：数据集导入导出、标注转换、任务状态机、推理前后处理。
- [ ] 边界与错误路径已覆盖：非法数据集路径越界、缺失模型产物、任务失败重试与幂等、推理输入非法尺寸/格式。
- [ ] detect 端到端跑通：数据集 → 训练 → 评估 → 导出 ONNX → 部署推理，返回结构化检测结果（命令：`bash scripts/e2e_detect.sh`，产出 `e2e-report.json`）。
- [ ] 前端保留并适配：`npm ci && npm run build` 通过，核心页面（数据集/标注/训练/模型）对接新后端 API 无阻断错误。
- [ ] 边缘部署包可构建：`bash deploy/edge/build_aarch64.sh` 产出 aarch64 运行包，并在至少一款目标设备（RK3588 / OrangePi 5B / OrangePi AI Pro）上完成一次推理验证并留运行日志。
- [ ] 华为云 DevKit 适配器可配置启用（AK/SK + region 走环境变量，不落库明文），未配置时本地功能不受影响（命令：`cargo test -p integrations` + 缺省配置启动冒烟）。
- [ ] 迭代闭环可演示：`bash scripts/e2e_iterate.sh` 触发数据回流 → 自动再训练 → 评估对比基线 → 重新部署，产出对比报告。

## Risks & Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| 绿地全栈重写范围大、周期长 | High | 按 P0–P6 分阶段交付，每阶段独立可验证，detect 单任务先闭环 |
| 前端与新后端契约漂移 | Med | OpenAPI 为单一契约源，CI 校验类型生成一致性 |
| ONNX Runtime 在 aarch64 边缘板的依赖/算子兼容 | High | 预编译静态依赖 + 目标设备实机验证，模型导出做算子集约束（opset 固定） |
| 华为云 DevKit/ModelArts/IoTDA 接口变动或配额限制 | Med | 适配器隔离 + 接口契约测试，云端能力一律可选、缺失时本地路径可用 |
| 自动再训练误触发导致资源浪费 | Med | 触发阈值与并发上限、人工审批兜底、任务幂等键 |
| 数据集与模型产物存储膨胀 | Low | 受管目录 + 清理策略 + 产物引用计数 |

## Open Questions

- 无（4 项设计决策已由 Issue 作者确认）。