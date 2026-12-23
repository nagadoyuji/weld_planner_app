"""
================================================================================
文件：server/routes_workspace.py
用途：动态工作区资产输入与场景编辑路由：
  - 查看当前完整工作区（硬件外参/自定义 CAD、工件清单、环境障碍清单）；
  - 上传并替换硬件/工件/环境 CAD 文件（STL/OBJ/PLY/STEP/URDF，原始二进制流零依赖）；
  - 上传/替换指定工件的焊缝标注 seams.json；
  - 实时更新任意工件或环境障碍物的 6-DoF 位姿 (xyz, rpy)、缩放与启用状态；
  - 新增/删除参数化障碍盒、删除工件/障碍物、以及微调硬件安装外参。
================================================================================
"""
from typing import Any, Dict

from fastapi import APIRouter, HTTPException, Query, Request

from shared.config_models import (
    CadUploadResult,
    EnvironmentObstacleCreateBox,
    EnvironmentObstacleTransformUpdate,
    HardwareTransformUpdate,
    WorkpieceOrderUpdate,
    WorkpieceTransformUpdate,
)

router = APIRouter(prefix='/api/v1/workspace', tags=['workspace'])


@router.get('/state', summary='获取当前工作区全部硬件/工件/环境 CAD 与 6-DoF 位姿状态')
def get_workspace_state(request: Request) -> Dict[str, Any]:
    return request.app.state.job_manager.get_workspace_state()


@router.post('/upload/cad-raw', response_model=CadUploadResult, summary='上传或替换硬件/工件/环境 CAD 文件（二进制流）')
async def upload_cad_raw(
    request: Request,
    category: str = Query(..., description='workpiece | environment | hardware_dog | hardware_arm | hardware_torch | hardware_sensor'),
    filename: str = Query(..., description='原始文件名（含后缀，如 part.stl / arm.urdf / fixture.obj）'),
    item_id: str = Query(default='', description='可选自定义 ID（已有 ID 则覆盖替换，留空按文件名生成）'),
    label: str = Query(default='', description='可选中文显示名称'),
    unit_scale: float = Query(default=1.0, gt=0.00001, le=1000.0, description='导入单位缩放（1.0=米，0.001=毫米转米）'),
) -> CadUploadResult:
    raw_bytes = await request.body()
    try:
        return request.app.state.job_manager.upload_cad_asset(
            category=category,
            filename=filename,
            raw_bytes=raw_bytes,
            item_id=item_id,
            label=label,
            unit_scale=unit_scale,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post('/upload/seams-raw', response_model=CadUploadResult, summary='为指定工件上传或替换焊缝标注 seams.json')
async def upload_seams_raw(
    request: Request,
    workpiece_id: str = Query(..., description='目标工件 ID'),
) -> CadUploadResult:
    raw_bytes = await request.body()
    try:
        return request.app.state.job_manager.upload_workpiece_seams(workpiece_id, raw_bytes)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.put('/workpieces/order', summary='调整多工件作业先后顺序')
def reorder_workpieces(body: WorkpieceOrderUpdate, request: Request) -> Dict[str, Any]:
    try:
        return request.app.state.job_manager.reorder_workpieces(body.workpiece_order)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.put('/workpieces/{workpiece_id}/transform', summary='实时更新工件 6-DoF 位姿、缩放、工装台尺寸与启用状态')
def update_workpiece_transform(workpiece_id: str, body: WorkpieceTransformUpdate, request: Request) -> Dict[str, Any]:
    try:
        return request.app.state.job_manager.update_workpiece_transform(workpiece_id, body)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.delete('/workpieces/{workpiece_id}', summary='从工作区移除指定工件')
def delete_workpiece(workpiece_id: str, request: Request) -> Dict[str, Any]:
    try:
        return request.app.state.job_manager.delete_workpiece(workpiece_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post('/environment/box', summary='新增参数化环境障碍盒（立柱/墙体/护栏/工装桌）')
def add_environment_box(body: EnvironmentObstacleCreateBox, request: Request) -> Dict[str, Any]:
    return request.app.state.job_manager.add_environment_box(body)


@router.put('/environment/{obstacle_id}/transform', summary='实时更新环境障碍 CAD 或障碍盒的 6-DoF 位姿与缩放')
def update_environment_transform(
    obstacle_id: str,
    body: EnvironmentObstacleTransformUpdate,
    request: Request,
) -> Dict[str, Any]:
    try:
        return request.app.state.job_manager.update_environment_transform(obstacle_id, body)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.delete('/environment/{obstacle_id}', summary='从工作区删除指定环境障碍物')
def delete_environment_obstacle(obstacle_id: str, request: Request) -> Dict[str, Any]:
    try:
        return request.app.state.job_manager.delete_environment_obstacle(obstacle_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.put('/hardware/transform', summary='微调硬件安装外参（装臂位置/姿态、机械臂自重、自定义 CAD 偏置）')
def update_hardware_transform(body: HardwareTransformUpdate, request: Request) -> Dict[str, Any]:
    return request.app.state.job_manager.update_hardware_transform(body)


@router.post('/reset', summary='重置当前工作区所有硬件/工件/环境修改回默认基线')
def reset_workspace(request: Request) -> Dict[str, Any]:
    return request.app.state.job_manager.reset_workspace()
