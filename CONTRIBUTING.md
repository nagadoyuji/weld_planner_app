# 团队协作与开发贡献指南（CONTRIBUTING）

本仓库（`weld_planner_app`）为独立 Git 工程，采用 **C/S 分离架构**，支持规划算法、后端服务、Qt 桌面界面与现场标定同事并行协作。

---

## 一、Git 分支与合并规范

| 分支类型 | 命名格式 | 用途说明 |
|---|---|---|
| 主干发布分支 | `main` | 始终保持可演示、全量 `pytest` 通过的稳定版本，禁止直接强推（`push --force`） |
| 集成分支 | `dev` | 日常功能集成与服务器联调分支 |
| 功能分支 | `feat/<模块>-<简述>` | 例如 `feat/core-keyframe-scan`、`feat/qt-seam-filter` |
| 修复分支 | `fix/<模块>-<简述>` | 例如 `fix/server-job-cancel`、`fix/fcl-zu7-capsule` |
| 文档与草案分支 | `docs/<主题>` | 例如 `docs/draft-spec-v02` |

---

## 二、提交信息规范（Conventional Commits）

格式：`<type>(<scope>): <简明中文或英文说明>`

- 常用 `type`：`feat`（新功能）、`fix`（缺陷修复）、`refactor`（重构）、`docs`（文档与草案）、`test`（测试）、`chore`（构建/部署脚本）
- 常用 `scope`：`shared`、`core`、`server`、`client_qt`、`configs`、`deploy`、`tests`
- 示例：
  - `feat(core): 支持 IL-PF170 精配准 10mm 等弧长扫描规划`
  - `fix(client_qt): 修复切换单缝扫描预览时激光扇面残留`
  - `feat(client_qt): 增加焊缝工艺顺序调整与单工件仿真切换`

---

## 三、开发边界与代码纪律

1. **严格维持分层依赖单向流动**：
   - `shared/` 不依赖 `core/`、`server/`、`client_qt/`；
   - `core/` 不依赖 ROS 2、不依赖 FastAPI、不依赖 PySide6；
   - `server/` 仅依赖 `shared/` 与 `core/`；
   - `client_qt/` 仅通过 HTTP/WebSocket 与 `server/` 通信，模型/契约统一复用 `shared/`。
2. **严禁硬编码**：硬件尺寸、外参、质量、工件摆放、扫描步距/工作距、安全门禁必须收口到 `configs/*.yaml`。
3. **注释与行尾规范**：
   - 所有源码与配置文件保持 **LF（`\n`）** 换行，并编写清晰准确的中文注释说明坐标系、单位（默认 SI：`m / rad / kg / s`，角度后缀显式标 `_deg`）与物理假设。
4. **资产体积与安全红线**：
   - 严禁向仓库提交原始 `.stp`/`.step`/`.sldasm`/录屏视频或单文件 `> 10 MB` 的未轻量化网格；
   - 严禁在任何代码、脚本或配置中写入真实服务器 IP、SSH 密钥、密码或 Token（部署脚本一律使用占位符或环境变量）。

---

## 四、提交 Pull Request 前的自检清单

- [ ] 本地运行 `pytest` 全部通过（尤其是 FK `< 1e-4 m`、坐标双向变换 `< 1e-6 m`、0 碰撞 / 0 越限 / 0 失稳门禁）；
- [ ] 修改接口或任务包字段时，已同步更新 `shared/` Pydantic 模型与对应 `tests/` 用例；
- [ ] 确认未触碰外部目录（如 `毕设/`、`毕设算法/` 与已有 ROS 2 仿真资产）；
- [ ] 若改动涉及服务器端依赖，已同步更新 `deploy/environment_server.yml` 与 `pyproject.toml`。
