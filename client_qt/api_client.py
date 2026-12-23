"""
================================================================================
文件：client_qt/api_client.py
用途：
  1. PlannerApiClient：封装全部 FastAPI /api/v1/* 客户端调用与远程轻量化资产缓存同步；
  2. LocalServerLauncher：一键本地后端直连管理器（优先复用本地可用进程或拉起子进程）；
  3. JobPollWorker：后台 QThread 轮询服务端异步重算进度，确保 Qt UI 线程永不卡顿。
================================================================================
"""
import hashlib
import os
import socket
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

import httpx
from PySide6.QtCore import QThread, Signal

from shared.config_models import (
    EnvironmentObstacleCreateBox,
    EnvironmentObstacleTransformUpdate,
    HardwareTransformUpdate,
    PlanComparisonResponse,
    ReplanRequest,
    SeamOrderUpdateRequest,
    WorkpieceOrderUpdate,
    WorkpieceTransformUpdate,
)
from shared.mission_models import MissionPlan


def _find_free_port(preferred: int = 18080) -> int:
    """优先申请 preferred 端口，若被占用则由操作系统分配空闲回环端口。"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(('127.0.0.1', preferred))
            return preferred
        except OSError:
            s.bind(('127.0.0.1', 0))
            return int(s.getsockname()[1])


class LocalServerLauncher:
    """管理「一键本地后端直连模式」的 Uvicorn 子进程生命周期。"""

    def __init__(self, app_root: str):
        self.app_root = app_root
        self._proc: Optional[subprocess.Popen] = None
        self.url: Optional[str] = None

    def start(self, preferred_port: int = 18080, timeout_sec: float = 20.0) -> str:
        """拉起本地 FastAPI 服务并等待 /api/v1/health 就绪，返回 http://127.0.0.1:<port>。"""
        if self._proc is not None and self._proc.poll() is None and self.url:
            return self.url

        port = _find_free_port(preferred_port)
        url = f'http://127.0.0.1:{port}'
        cmd = [sys.executable, '-m', 'server.run_server', '--host', '127.0.0.1', '--port', str(port)]
        creation_flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        self._proc = subprocess.Popen(
            cmd,
            cwd=self.app_root,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=creation_flags,
        )

        t0 = time.time()
        # 必须设 trust_env=False，防止 Windows 系统代理（如 Clash）劫持 127.0.0.1 本地回环请求
        with httpx.Client(timeout=2.0, trust_env=False) as cli:
            while time.time() - t0 < timeout_sec:
                if self._proc.poll() is not None:
                    err_txt = ''
                    if self._proc.stderr:
                        err_txt = self._proc.stderr.read().decode('utf-8', errors='replace')[-600:]
                    raise RuntimeError(f'本地后端进程提前退出（code={self._proc.returncode}）:\n{err_txt}')
                try:
                    r = cli.get(f'{url}/api/v1/health')
                    if r.status_code == 200:
                        self.url = url
                        return url
                except Exception:
                    pass
                time.sleep(0.25)

        self.stop()
        raise TimeoutError(f'本地后端启动超时（>{timeout_sec}s）')

    def stop(self) -> None:
        """优雅关闭本地后端子进程，避免残留僵尸端口。"""
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        self.url = None


class PlannerApiClient:
    """FastAPI 无头规划后端强类型 HTTP 客户端。"""

    def __init__(self, base_url: str = 'http://127.0.0.1:8000', timeout_sec: float = 15.0):
        self.base_url = base_url.rstrip('/')
        self.timeout_sec = float(timeout_sec)

    def _client(self, timeout: Optional[float] = None) -> httpx.Client:
        # C/S 联调直连本地/局域网/SSH 端口转发地址，关闭系统代理继承避免 127.0.0.1 超时
        return httpx.Client(base_url=self.base_url, timeout=timeout or self.timeout_sec, trust_env=False)

    def health(self) -> Dict[str, Any]:
        with self._client(5.0) as c:
            r = c.get('/api/v1/health')
            r.raise_for_status()
            return r.json()

    def list_scenes(self) -> List[Dict[str, Any]]:
        with self._client(8.0) as c:
            r = c.get('/api/v1/scenes')
            r.raise_for_status()
            return r.json()

    def get_default_config(self) -> Dict[str, Any]:
        with self._client(8.0) as c:
            r = c.get('/api/v1/config/default')
            r.raise_for_status()
            return r.json()

    def get_current_plan(self) -> MissionPlan:
        with self._client(30.0) as c:
            r = c.get('/api/v1/plans/current')
            r.raise_for_status()
            return MissionPlan.model_validate(r.json())

    def get_plan(self, plan_id: str) -> MissionPlan:
        with self._client(30.0) as c:
            r = c.get(f'/api/v1/plans/{plan_id}')
            r.raise_for_status()
            return MissionPlan.model_validate(r.json())

    def list_plans(self) -> List[Dict[str, Any]]:
        with self._client(10.0) as c:
            r = c.get('/api/v1/plans/list')
            r.raise_for_status()
            return r.json()

    def get_seam_scan(self, plan_id: str, seam_id: str) -> Dict[str, Any]:
        with self._client(15.0) as c:
            r = c.get(f'/api/v1/plans/{plan_id}/seams/{seam_id}/scan')
            r.raise_for_status()
            return r.json()

    def submit_replan(self, req: ReplanRequest) -> Dict[str, Any]:
        with self._client(15.0) as c:
            r = c.post('/api/v1/jobs/replan', json=req.model_dump(mode='json', exclude_none=True))
            r.raise_for_status()
            return r.json()

    def get_job(self, job_id: str) -> Dict[str, Any]:
        with self._client(8.0) as c:
            r = c.get(f'/api/v1/jobs/{job_id}')
            r.raise_for_status()
            return r.json()

    def update_seam_order(self, plan_id: str, req: SeamOrderUpdateRequest) -> Dict[str, Any]:
        with self._client(30.0) as c:
            r = c.post(f'/api/v1/plans/{plan_id}/seam-order', json=req.model_dump(mode='json'))
            r.raise_for_status()
            return r.json()

    def compare_plans(self, base_id: str, target_id: str) -> PlanComparisonResponse:
        with self._client(10.0) as c:
            r = c.get('/api/v1/plans/compare', params={'base_id': base_id, 'target_id': target_id})
            r.raise_for_status()
            return PlanComparisonResponse.model_validate(r.json())

    def export_json_bytes(self, plan_id: str) -> bytes:
        with self._client(30.0) as c:
            r = c.get(f'/api/v1/plans/{plan_id}/export/json')
            r.raise_for_status()
            return r.content

    def export_html_bytes(self, plan_id: str) -> bytes:
        with self._client(30.0) as c:
            r = c.get(f'/api/v1/plans/{plan_id}/export/html')
            r.raise_for_status()
            return r.content

    # --------------------------------------------------------------------------
    # 动态工作区：硬件 / 工件 / 环境 CAD 上传替换与 6-DoF 实时调位接口
    # --------------------------------------------------------------------------

    def get_workspace_state(self) -> Dict[str, Any]:
        with self._client(12.0) as c:
            r = c.get('/api/v1/workspace/state')
            r.raise_for_status()
            return r.json()

    def upload_cad_file(
        self,
        category: str,
        file_path: str,
        item_id: str = '',
        label: str = '',
        unit_scale: float = 1.0,
    ) -> Dict[str, Any]:
        with open(file_path, 'rb') as f:
            raw = f.read()
        params = {
            'category': category,
            'filename': os.path.basename(file_path),
            'item_id': item_id,
            'label': label,
            'unit_scale': float(unit_scale),
        }
        with self._client(60.0) as c:
            r = c.post(
                '/api/v1/workspace/upload/cad-raw',
                params=params,
                content=raw,
                headers={'Content-Type': 'application/octet-stream'},
            )
            r.raise_for_status()
            return r.json()

    def upload_seams_file(self, workpiece_id: str, file_path: str) -> Dict[str, Any]:
        with open(file_path, 'rb') as f:
            raw = f.read()
        with self._client(30.0) as c:
            r = c.post(
                '/api/v1/workspace/upload/seams-raw',
                params={'workpiece_id': workpiece_id},
                content=raw,
                headers={'Content-Type': 'application/octet-stream'},
            )
            r.raise_for_status()
            return r.json()

    def update_workpiece_transform(self, workpiece_id: str, upd: WorkpieceTransformUpdate) -> Dict[str, Any]:
        with self._client(15.0) as c:
            r = c.put(
                f'/api/v1/workspace/workpieces/{workpiece_id}/transform',
                json=upd.model_dump(mode='json', exclude_none=True),
            )
            r.raise_for_status()
            return r.json()

    def reorder_workpieces(self, workpiece_order: List[str]) -> Dict[str, Any]:
        req = WorkpieceOrderUpdate(workpiece_order=list(workpiece_order))
        with self._client(15.0) as c:
            r = c.put('/api/v1/workspace/workpieces/order', json=req.model_dump(mode='json'))
            r.raise_for_status()
            return r.json()

    def delete_workpiece(self, workpiece_id: str) -> Dict[str, Any]:
        with self._client(15.0) as c:
            r = c.delete(f'/api/v1/workspace/workpieces/{workpiece_id}')
            r.raise_for_status()
            return r.json()

    def add_environment_box(self, req: EnvironmentObstacleCreateBox) -> Dict[str, Any]:
        with self._client(15.0) as c:
            r = c.post('/api/v1/workspace/environment/box', json=req.model_dump(mode='json', exclude_none=True))
            r.raise_for_status()
            return r.json()

    def update_environment_transform(self, obstacle_id: str, upd: EnvironmentObstacleTransformUpdate) -> Dict[str, Any]:
        with self._client(15.0) as c:
            r = c.put(
                f'/api/v1/workspace/environment/{obstacle_id}/transform',
                json=upd.model_dump(mode='json', exclude_none=True),
            )
            r.raise_for_status()
            return r.json()

    def delete_environment_obstacle(self, obstacle_id: str) -> Dict[str, Any]:
        with self._client(15.0) as c:
            r = c.delete(f'/api/v1/workspace/environment/{obstacle_id}')
            r.raise_for_status()
            return r.json()

    def update_hardware_transform(self, upd: HardwareTransformUpdate) -> Dict[str, Any]:
        with self._client(15.0) as c:
            r = c.put('/api/v1/workspace/hardware/transform', json=upd.model_dump(mode='json', exclude_none=True))
            r.raise_for_status()
            return r.json()

    def reset_workspace(self) -> Dict[str, Any]:
        with self._client(15.0) as c:
            r = c.post('/api/v1/workspace/reset')
            r.raise_for_status()
            return r.json()

    def sync_assets(self, local_root: str) -> str:
        """若本地已有完整 assets/ 则直接复用；连接远程服务器时按 SHA256 增量同步缺失网格。"""
        with self._client(20.0) as c:
            r = c.get('/api/v1/assets/manifest')
            r.raise_for_status()
            manifest = r.json()

        for item in manifest.get('files', []):
            rel = item['rel_path']
            expected_sha = item['sha256']
            dst = os.path.normpath(os.path.join(local_root, rel))
            need_dl = True
            if os.path.isfile(dst) and os.path.getsize(dst) == int(item['size_bytes']):
                h = hashlib.sha256()
                with open(dst, 'rb') as f:
                    for ch in iter(lambda: f.read(65536), b''):
                        h.update(ch)
                if h.hexdigest() == expected_sha:
                    need_dl = False
            if need_dl:
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with self._client(60.0) as c:
                    dl = c.get(f'/api/v1/assets/file/{rel}')
                    dl.raise_for_status()
                    with open(dst, 'wb') as f:
                        f.write(dl.content)
        return local_root


class JobPollWorker(QThread):
    """后台轮询线程：非阻塞追踪异步规划重算进度并通知主界面。"""

    progress_changed = Signal(dict)
    job_succeeded = Signal(dict)
    job_failed = Signal(str)

    def __init__(self, api: PlannerApiClient, job_id: str, parent=None):
        super().__init__(parent)
        self.api = api
        self.job_id = job_id
        self._stop = False

    def request_stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        while not self._stop:
            try:
                status = self.api.get_job(self.job_id)
                self.progress_changed.emit(status)
                st = status.get('state')
                if st == 'succeeded':
                    self.job_succeeded.emit(status)
                    return
                if st == 'failed':
                    self.job_failed.emit(status.get('error') or status.get('message') or '后台重算失败')
                    return
            except Exception as exc:
                self.job_failed.emit(f'轮询任务状态失败: {exc}')
                return
            time.sleep(0.35)
