"""
================================================================================
文件：server/routes_assets.py
用途：健康检查、场景列表、默认配置及轻量化 3D 资产清单与流式下载路由。
================================================================================
"""
import hashlib
import os
from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from core.collision import get_collision_backend_name
from shared.config_models import AssetFileItem, AssetManifest, HealthResponse, SceneSummary

router = APIRouter(prefix='/api/v1', tags=['assets'])


def _classify_asset(rel_path: str) -> str:
    norm = rel_path.replace('\\', '/')
    if 'uploads/' in norm:
        return 'upload'
    if 'generated_demo/' in norm:
        return 'demo'
    if 'meshes/q2b/' in norm:
        return 'q2b'
    if 'meshes/jaka_zu7/' in norm:
        return 'jaka_zu7'
    if 'meshes/workpieces/' in norm:
        return 'workpiece'
    if 'urdf/' in norm:
        return 'urdf'
    return 'seams'


@router.get('/health', response_model=HealthResponse, summary='后端健康状态检查')
def get_health(request: Request) -> HealthResponse:
    jm = request.app.state.job_manager
    return HealthResponse(
        status='ok',
        collision_backend=get_collision_backend_name(),
        asset_mode=jm.base_cfg.get('_asset_mode', 'local_real'),
        cpu_count=os.cpu_count() or 1,
        current_plan_id=jm.current_plan_id,
        active_jobs=jm.active_job_count(),
        ros2_dependency=False,
    )


@router.get('/scenes', response_model=List[SceneSummary], summary='列出可用离线规划场景')
def list_scenes(request: Request) -> List[SceneSummary]:
    jm = request.app.state.job_manager
    sc = jm.base_cfg['scene']
    wps = sc['workpieces']
    return [
        SceneSummary(
            scene_id=sc['scene_id'],
            scene_name=sc.get('scene_name', sc['scene_id']),
            available_workpieces=list(wps.keys()),
            default_workpiece_order=list(sc['workpiece_order']),
            workpiece_labels={k: v.get('label', k) for k, v in wps.items()},
            default_config_files=dict(jm.base_cfg['config_files']),
        )
    ]


@router.get('/config/default', summary='获取当前默认硬件、场景、扫描与工艺配置')
def get_default_config(request: Request) -> Dict[str, Any]:
    return request.app.state.job_manager.get_public_default_config()


@router.get('/assets/manifest', response_model=AssetManifest, summary='获取全部 3D 模型与运行资产清单')
def get_asset_manifest(request: Request) -> AssetManifest:
    jm = request.app.state.job_manager
    assets_root = os.path.join(jm.app_root, 'assets')
    items: List[AssetFileItem] = []
    tot_bytes = 0
    for dirpath, _, filenames in os.walk(assets_root):
        for fn in sorted(filenames):
            if fn in ('.gitkeep', 'README.md'):
                continue
            full_p = os.path.join(dirpath, fn)
            rel_p = os.path.relpath(full_p, jm.app_root).replace('\\', '/')
            sz = os.path.getsize(full_p)
            h = hashlib.sha256()
            with open(full_p, 'rb') as f:
                for chunk in iter(lambda: f.read(65536), b''):
                    h.update(chunk)
            items.append(AssetFileItem(
                rel_path=rel_p,
                size_bytes=sz,
                sha256=h.hexdigest(),
                category=_classify_asset(rel_p),
            ))
            tot_bytes += sz
    items.sort(key=lambda x: x.rel_path)
    return AssetManifest(total_files=len(items), total_bytes=tot_bytes, files=items)


@router.get('/assets/file/{rel_path:path}', summary='流式下载指定 STL 网格或资产文件')
def download_asset_file(rel_path: str, request: Request) -> FileResponse:
    jm = request.app.state.job_manager
    assets_root = os.path.abspath(os.path.join(jm.app_root, 'assets'))
    # 支持传入 assets/... 或相对 assets/ 的路径，并严格防路径穿越
    cleaned = rel_path.lstrip('/').replace('\\', '/')
    if cleaned.startswith('assets/'):
        target = os.path.abspath(os.path.join(jm.app_root, cleaned))
    else:
        target = os.path.abspath(os.path.join(assets_root, cleaned))

    if os.path.commonpath([assets_root, target]) != assets_root or not os.path.isfile(target):
        raise HTTPException(status_code=404, detail=f'资产文件不存在或路径非法: {rel_path}')
    return FileResponse(target, filename=os.path.basename(target))
