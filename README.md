# 移动焊接机器人离线全局规划与精配准扫描软件（`weld_planner_app`）

面向移动焊接机器人（`Q2B 四激光版 + JAKA Zu7 + 35° 弯颈焊枪 + IL-PF170`）的 **C/S 分离** 离线全局规划与精配准扫描软件（**不依赖 ROS 2 运行时**），支持**单工件或多工件**仿真、自定义**焊缝焊接先后顺序**、到站精配准扫描预览与整机 3D 重心稳定监控。

---

## 一、项目架构

### 1. C/S 分离架构

```mermaid
flowchart LR
    subgraph Client["本地 Qt 客户端 (client_qt/, 本地 GPU 渲染)"]
        UI["PySide6 主窗口\n(焊缝顺序/站位树 / 3D视窗 / 参数与重心仪表 / 时间轴)"]
        V3D["PyVista / VTK 3D 视窗"]
        API_C["HTTP / WebSocket 客户端\n(远程服务器 / 一键本地后端直连)"]
        UI --> V3D
        UI --> API_C
    end

    subgraph Shared["前后端共用契约 (shared/)"]
        SCH["Pydantic v2 强类型数据模型与枚举"]
    end

    subgraph Server["无头后端服务 (server/, 无 root / 无 docker Linux 服务器)"]
        FA["FastAPI + Uvicorn (REST / 异步任务队列 / 静态资产 / 导出)"]
    end

    subgraph Core["纯 Python 无头规划内核 (core/, 零 ROS 2 依赖)"]
        K["Zu7 运动学 + Q2B 五档质心 + 17部件 FCL + FOV"]
        P["单/多工件双重可达性选站 + 焊缝顺序编排 + 10mm 扫描轨迹规划"]
        K --> P
    end

    API_C <-->|"HTTP JSON / 轮询-WS\n(支持 SSH 端口转发)"| FA
    Client -.-> Shared
    Server -.-> Shared
    FA --> Core
```

### 2. 目录结构

```text
weld_planner_app/
├── shared/          # 前后端共用的 Pydantic v2 数据模型与枚举
├── core/            # 纯 Python 无头规划内核（运动学、质心、FCL/FOV、选站、扫描规划、报告导出）
├── server/          # FastAPI 无头后端服务（场景与资产、单/多工件重算、焊缝顺序、导出接口）
├── client_qt/       # PySide6 + PyVista/VTK 本地 GPU 3D 桌面客户端
├── assets/          # 资产目录说明（Git 不含真实私有 CAD，支持 UI/API 动态上传与本地占位自动生成）
├── configs/         # 硬件装配、单/多工件场景、扫描与焊接工艺/焊序通用 YAML 模板
├── deploy/          # 无 root / 无 docker Linux 服务器 Conda 安装与启动脚本、联调指南
└── tests/           # pytest 自动化测试套件（含零真实资产模式与 CAD 上传/调位测试）
```

> **资产隔离说明**：本仓库不含任何真实硬件/工件/环境 CAD 文件。克隆后首次启动会自动生成轻量几何占位演示模型；在客户端「导入 / 调位 CAD」面板或通过 `/api/v1/workspace/*` 接口即可随时上传、替换任意硬件/工件/环境 CAD 并实时调整 6-DoF 摆放位姿（详见 `assets/README.md`）。

---

## 二、使用方法

### 1. 服务器端部署与启动（无 root / 无 docker Linux）

```bash
# 1) 在 ~/miniforge3 创建无头后端 Conda 环境（含原生 C++ python-fcl）
bash deploy/install_server_conda.sh

# 2) 启动 FastAPI 后端服务（默认仅监听本机 127.0.0.1:8000，配合 SSH 端口转发安全访问）
bash deploy/start_server.sh --host 127.0.0.1 --port 8000
```

详细服务器配置说明请参阅 `deploy/DEPLOY_GUIDE.md`。

### 2. 本地 Qt 客户端连接远程服务器（推荐：SSH 端口转发）

```bash
# 终端 1：建立本地到测试服务器的 SSH 端口转发
ssh -N -L 18000:127.0.0.1:8000 <user>@<server-host>

# 终端 2：启动本地 Qt 客户端连接转发端口
python -m client_qt.app --server-url http://127.0.0.1:18000
```

### 3. 本地一键离线演示模式（无网直连）

```bash
# 客户端自动拉起本机 FastAPI 后端并加载预置双工件基线方案
python -m client_qt.app --local
```

### 4. 客户端核心操作速览

1. **上传/替换硬件、工件与环境 CAD 并调位**：点击顶部「导入 / 调位 CAD」（右侧「资产与场景」页签），上传或替换机器狗/机械臂/焊枪/相机/工件/环境障碍 CAD（支持 `.stl/.obj/.ply/.step/.urdf` 及焊缝 JSON），通过 `X/Y/Z/Roll/Pitch/Yaw/Scale` 在 3D 视窗实时调整位置并直接纳入 FCL 与 A* 避障重算；
2. **单工件 / 多工件切换**：在右侧「参数重算」勾选参与本次仿真的工件（支持单选或多选），点击「提交重算」；
3. **焊缝焊接顺序编排**：在左侧「焊缝与工艺顺序」中选中焊缝，通过 `置顶 / 上移 / 下移 / 置底` 调整先焊哪条，点击「应用顺序」即可秒级重排或按新工艺顺序重算站位；
4. **单焊缝精配准扫描预览**：在左侧列表或 3D 视窗右键点击任意可达焊缝，点击「预览选中焊缝扫描」，即可切换至对应站位与最佳站姿，单独回放 10 mm 连续扫描与激光扇面覆盖；
5. **导出交付产物**：点击工具栏「导出任务包 JSON」或「导出甲方 HTML 报告」。

### 5. 运行自动化测试

```bash
pytest
```
