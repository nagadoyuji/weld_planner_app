# 部署与联调操作指南（DEPLOY_GUIDE）

本指南覆盖 **无 root / 无 docker Linux 测试服务器部署**、**SSH 端口转发远程联调** 与 **本地 Windows 一键离线演示** 三种典型场景。

---

## 一、无 root / 无 docker Linux 测试服务器部署（无头后端）

本软件后端完全脱离 ROS 2 与 X11/OpenGL，无需 `sudo`、无需 Docker、不会触发 X11 GLX 崩溃。

### 1. 拉取代码并安装独立 Conda 环境
```bash
git clone <your-repo-url> ~/weld_planner_app
cd ~/weld_planner_app

# 若服务器访问外网需走本地代理，可先设置：
# export http_proxy=http://127.0.0.1:7890 https_proxy=http://127.0.0.1:7890

bash deploy/install_server_conda.sh
```

### 2. 运行自动化自检（确认原生 C++ `python-fcl` 与全部门禁通过）
```bash
source ~/miniforge3/etc/profile.d/conda.sh
conda activate weld_planner_server
cd ~/weld_planner_app
pytest
```

### 3. 启动无头 FastAPI 后端服务
推荐仅监听服务器回环地址 `127.0.0.1:8000`（外部统一经 SSH 加密隧道访问）：
```bash
# 后台守护运行（日志输出至 logs/server.log）
bash deploy/start_server.sh --daemon --host 127.0.0.1 --port 8000

# 健康探活
curl -s http://127.0.0.1:8000/api/v1/health
```

停止后台服务：
```bash
kill "$(cat ~/weld_planner_app/logs/server.pid)"
```

---

## 二、本地 Windows / Linux Qt 客户端远程联调（SSH 端口转发）

客户端使用本机显卡（如 RTX 5060）本地渲染 3D 场景，所有重算任务交由测试服务器多核执行。

### 1. 本地创建 Qt 客户端环境（一次性）
```powershell
conda env create -f deploy/environment_client_win.yml
conda activate weld_planner_client
```

### 2. 建立 SSH 端口转发（本机终端 1）
```bash
# 将服务器 127.0.0.1:8000 映射到本地 127.0.0.1:18000
# （若已在本机 ~/.ssh/config 配置别名如 ubuntu-test-vm，直接替换 <user>@<server-host>）
ssh -N -L 18000:127.0.0.1:8000 <user>@<server-host>
```

### 3. 启动 Qt 桌面客户端连接远程后端（本机终端 2）
```powershell
conda activate weld_planner_client
cd D:\workspace\焊接机器\weld_planner_app
python -m client_qt.app --server-url http://127.0.0.1:18000
```
首次连接远程服务器时，客户端会自动按 `/api/v1/assets/manifest` 的 SHA256 清单增量同步缺失的轻量化 STL 网格。

---

## 三、本地演示两种模式（甲方现场无网直连）

### 方式 A：纯 Windows 一键本地直连（无需 WSL、无需网络）
```powershell
conda activate weld_planner_client
cd D:\workspace\焊接机器\weld_planner_app
python -m client_qt.app --local
```
客户端将自动拉起本地 FastAPI 子进程并秒级加载预置全精度基线 `configs/default_mission_plan_zu7.json`。

### 方式 B：Windows Qt 客户端 + 本机 WSL2 原生 C++ FCL 后端（推荐开发联调）
在 WSL2 终端启动带原生 C++ `python-fcl` 的后端（Windows 11 `networkingMode=mirrored` 下回环端口自动互通）：
```bash
cd /mnt/d/workspace/焊接机器/weld_planner_app
bash deploy/start_server.sh --host 127.0.0.1 --port 8000
```
（若已在 WSL2 复用现有 `~/.step_venv` + `.venv_wsl` 轻量组合环境，也可运行：
`PYTHONPATH="$PWD/.venv_wsl:$PWD" ~/.step_venv/bin/python -m server.run_server --host 127.0.0.1 --port 8000`）
然后在 Windows 直接启动客户端连 `http://127.0.0.1:8000`：
```powershell
conda activate weld_planner_client
cd D:\workspace\焊接机器\weld_planner_app
python -m client_qt.app --server-url http://127.0.0.1:8000
```
