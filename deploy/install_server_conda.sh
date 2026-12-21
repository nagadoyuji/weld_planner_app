#!/usr/bin/env bash
# ==============================================================================
# 文件：deploy/install_server_conda.sh
# 用途：在无 root / 无 docker 的 Linux 测试服务器（如 ~/miniforge3）一键创建
#       weld_planner_server 无头规划后端 Conda 环境（清华源，支持可选本地代理）。
# 用法：
#   bash deploy/install_server_conda.sh
#   # 若服务器需走代理访问外网，可先导出：
#   # export http_proxy=http://127.0.0.1:7890 https_proxy=http://127.0.0.1:7890
# ==============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ENV_NAME="weld_planner_server"

# 自动探测无 root 用户常见的 Miniforge / Miniconda 安装路径
CONDA_BASE=""
for cand in "$HOME/miniforge3" "$HOME/miniconda3" "$HOME/mambaforge" "$HOME/anaconda3"; do
  if [ -f "$cand/etc/profile.d/conda.sh" ]; then
    CONDA_BASE="$cand"
    break
  fi
done

if [ -z "$CONDA_BASE" ]; then
  echo "[ERROR] 未找到用户的 Miniforge/Miniconda，请先安装至 ~/miniforge3 或手动激活 conda。"
  exit 1
fi

# shellcheck disable=SC1091
source "$CONDA_BASE/etc/profile.d/conda.sh"

echo "[1/3] 使用 $CONDA_BASE 创建/更新 Conda 环境: $ENV_NAME"
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda env update -n "$ENV_NAME" -f "$SCRIPT_DIR/environment_server.yml" --prune
else
  conda env create -f "$SCRIPT_DIR/environment_server.yml"
fi

conda activate "$ENV_NAME"
echo "[2/3] 校验核心依赖（含原生 C++ python-fcl 与 VTK）..."
python -c "
import numpy, scipy, yaml, fcl, trimesh, fastapi, uvicorn, pydantic, pytest
from vtkmodules.vtkCommonDataModel import vtkCellLocator
print('SERVER_ENV_OK:', 'fcl=' + str(fcl.__version__), 'vtkCellLocator=OK')
"

echo "[3/3] 安装完成！请运行以下脚本启动无头规划服务："
echo "      bash $APP_ROOT/deploy/start_server.sh --host 127.0.0.1 --port 8000"
