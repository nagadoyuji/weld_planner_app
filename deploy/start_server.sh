#!/usr/bin/env bash
# ==============================================================================
# 文件：deploy/start_server.sh
# 用途：在 Linux 测试服务器启动 FastAPI 无头离线规划后端服务（支持前台与后台守护模式）。
# 用法：
#   # 前台调试启动（默认仅监听 127.0.0.1:8000，配合 SSH 端口转发安全连接）
#   bash deploy/start_server.sh --host 127.0.0.1 --port 8000
#
#   # 后台守护启动（日志写入 logs/server.log）
#   bash deploy/start_server.sh --daemon --host 127.0.0.1 --port 8000
# ==============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ENV_NAME="weld_planner_server"
HOST="127.0.0.1"
PORT="8000"
DAEMON=0

while [ $# -gt 0 ]; do
  case "$1" in
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --daemon) DAEMON=1; shift 1 ;;
    *) echo "未知参数: $1"; exit 1 ;;
  esac
done

for cand in "$HOME/miniforge3" "$HOME/miniconda3" "$HOME/mambaforge" "$HOME/anaconda3"; do
  if [ -f "$cand/etc/profile.d/conda.sh" ]; then
    # shellcheck disable=SC1091
    source "$cand/etc/profile.d/conda.sh"
    break
  fi
done

conda activate "$ENV_NAME"
cd "$APP_ROOT"
mkdir -p "$APP_ROOT/logs"

if [ "$DAEMON" -eq 1 ]; then
  nohup python -m server.run_server --host "$HOST" --port "$PORT" > "$APP_ROOT/logs/server.log" 2>&1 &
  PID=$!
  echo "$PID" > "$APP_ROOT/logs/server.pid"
  echo "[OK] 后端服务已后台启动: PID=$PID, URL=http://${HOST}:${PORT}, 日志=$APP_ROOT/logs/server.log"
else
  echo "[OK] 前台启动后端服务: http://${HOST}:${PORT}"
  exec python -m server.run_server --host "$HOST" --port "$PORT"
fi
