# AGENTS.md

本仓库由多个 Agent 协作交付（issue / coding / qa / sre）。约定如下，违反即视为交付缺陷。

## 交付必须可取证

1. **提交必须落远端**：任何「已完成」的声明都必须对应可访问的远端 ref。禁止只把代码留在临时工作区并声称完成。
2. **交付三要素**：分支 `feat/issue-<N>`、目标基线 `<base>`（缺省 `main`）、PR 编号与 `head.sha`。交接（A2A handoff）的 context 必须写明这三项。
3. **不可写会话**：若 git 工作区只读，必须随交接附 `git diff --binary` 补丁（必要时附 bundle），并在评论中给出 `git apply -p1` 的接力命令；不得声称「已推送」。
4. **验证可复跑**：验收命令必须在仓库内存在且可执行（`cargo test --workspace`、`bash scripts/e2e_detect.sh`、`bash scripts/e2e_iterate.sh`、`bash deploy/edge/build_aarch64.sh`）。自述结论不算证据，需附命令输出或产物文件路径。

## 契约

- `crates/api/openapi.json` 是前后端唯一接口契约源；改接口先改它。
- 数据文件只允许落在受管根目录内，跨根路径一律拒绝（见 `crates/domain/src/guard.rs`）。
- 华为云凭据只从环境变量读取，禁止写入数据库、日志、评论或提交。

## 测试

- 一个原子变更一个提交；修复 bug 先写能复现的失败测试。
- `cargo test --workspace` 必须全绿；e2e 产物（`e2e-report.json` / `iterate-report.json`）不入库。