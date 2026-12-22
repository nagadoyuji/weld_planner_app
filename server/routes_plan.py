"""
================================================================================
文件：server/routes_plan.py
用途：离线规划方案读取、单焊缝精配准扫描查询、焊缝顺序编排、异步重算与进度推送、
      前后对比与 JSON / HTML 交付物导出路由。
================================================================================
"""
import asyncio
import json
from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, Response

from core.handoff_export import build_team_handoff_json
from core.html_report import generate_html_report
from shared.config_models import (
    JobStatusResponse,
    PlanComparisonResponse,
    ReplanRequest,
    SeamOrderUpdateRequest,
)
from shared.enums import JobState
from shared.mission_models import MissionPlan

router = APIRouter(prefix='/api/v1', tags=['planning'])


@router.get('/plans/current', response_model=MissionPlan, summary='获取当前最新完整任务包')
def get_current_plan(request: Request) -> MissionPlan:
    plan = request.app.state.job_manager.get_plan(None)
    if plan is None:
        raise HTTPException(status_code=404, detail='当前尚未生成规划方案，请先调用 POST /api/v1/jobs/replan')
    return plan


@router.get('/plans/list', summary='列出已缓存的历史规划方案摘要')
def list_plans(request: Request) -> List[Dict[str, Any]]:
    return request.app.state.job_manager.list_plans_summary()


@router.get('/plans/compare', response_model=PlanComparisonResponse, summary='对比两次规划结果的覆盖率与站位差值')
def compare_plans(
    request: Request,
    base_id: str = Query(..., description='基准方案 plan_id'),
    target_id: str = Query(..., description='目标方案 plan_id'),
) -> PlanComparisonResponse:
    try:
        return request.app.state.job_manager.compare_plans(base_id, target_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get('/plans/{plan_id}', response_model=MissionPlan, summary='按 plan_id 获取指定任务包')
def get_plan_by_id(plan_id: str, request: Request) -> MissionPlan:
    plan = request.app.state.job_manager.get_plan(plan_id)
    if plan is None:
        raise HTTPException(status_code=404, detail=f'未找到方案: {plan_id}')
    return plan


@router.get('/plans/{plan_id}/seams/{seam_id}/scan', summary='获取指定焊缝所属站位的阶段二采集点与阶段三焊接轨迹详情')
def get_seam_scan_detail(plan_id: str, seam_id: str, request: Request) -> Dict[str, Any]:
    plan = request.app.state.job_manager.get_plan(plan_id)
    if plan is None:
        raise HTTPException(status_code=404, detail=f'未找到方案: {plan_id}')
    audit = next((a for a in plan.reachability_audit if a.seam_id == seam_id), None)
    if audit is None:
        raise HTTPException(status_code=404, detail=f'方案 {plan_id} 中不存在焊缝: {seam_id}')

    matched_entries = []
    for st in plan.weld_stations:
        w_tasks = [t for t in st.weld_tasks if t.seam_id == seam_id]
        s_tasks = [t for t in st.scan_tasks if t.seam_id == seam_id]
        if w_tasks or s_tasks:
            matched_entries.append({
                'station_id': st.station_id,
                'exec_order': st.exec_order,
                'workpiece_id': st.workpiece_id,
                'workpiece_frame': st.workpiece_frame,
                'dog_pose_wp_xyyaw': st.dog_pose_wp_xyyaw,
                'dog_pose_map_xyyaw': st.dog_pose_map_xyyaw,
                'stance': st.stance.value,
                'stance_zh': st.stance_zh,
                'body_pose_detail': st.body_pose_detail.model_dump(mode='json'),
                'stability': st.stability.model_dump(mode='json'),
                'capture_plan': st.capture_plan.model_dump(mode='json') if st.capture_plan else None,
                'weld_tasks': [t.model_dump(mode='json') for t in w_tasks],
                'tasks': [t.model_dump(mode='json') for t in (w_tasks if w_tasks else s_tasks)],
            })

    wp_summary = plan.workpieces.get(audit.workpiece_id)
    return {
        'plan_id': plan.metadata.plan_id,
        'seam_id': seam_id,
        'audit': audit.model_dump(mode='json'),
        'workpiece': wp_summary.model_dump(mode='json') if wp_summary else None,
        'station_scans': matched_entries,
    }


@router.post('/plans/{plan_id}/seam-order', summary='更新焊缝焊接先后顺序（支持秒级重排或触发全量重算）')
def update_seam_order(plan_id: str, req: SeamOrderUpdateRequest, request: Request) -> Dict[str, Any]:
    try:
        res = request.app.state.job_manager.apply_seam_order(plan_id, req)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    if res['mode'] == 'instant_reorder':
        return {'mode': 'instant_reorder', 'plan': res['plan'].model_dump(mode='json')}
    return {'mode': 'async_replan', 'job': res['job'].model_dump(mode='json')}


@router.post('/jobs/replan', response_model=JobStatusResponse, summary='提交异步离线规划/单多工件参数重算任务')
def submit_replan_job(req: ReplanRequest, request: Request) -> JobStatusResponse:
    return request.app.state.job_manager.submit_replan(req)


@router.get('/jobs/{job_id}', response_model=JobStatusResponse, summary='查询异步重算任务进度与结果')
def get_job_status(job_id: str, request: Request) -> JobStatusResponse:
    job = request.app.state.job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f'未找到任务: {job_id}')
    return job


@router.websocket('/jobs/{job_id}/ws')
async def stream_job_progress(websocket: WebSocket, job_id: str) -> None:
    """WebSocket 实时推送异步规划任务进度，结束后自动关闭连接。"""
    await websocket.accept()
    jm = websocket.app.state.job_manager
    try:
        while True:
            job = jm.get_job(job_id)
            if job is None:
                await websocket.send_json({'error': f'未找到任务: {job_id}'})
                await websocket.close(code=1008)
                return
            await websocket.send_json(job.model_dump(mode='json'))
            if job.state in (JobState.SUCCEEDED, JobState.FAILED):
                await websocket.close(code=1000)
                return
            await asyncio.sleep(0.25)
    except WebSocketDisconnect:
        return


@router.get('/plans/{plan_id}/export/json', summary='导出三阶段在线团队精简带注释任务包 JSON（支持 format=handoff|full）')
def export_plan_json(
    plan_id: str,
    request: Request,
    format: str = Query(
        default='handoff',
        pattern='^(handoff|full)$',
        description='handoff=面向在线导航/配准/臂控团队的精简带注释三阶段格式（默认）；full=完整内部仿真任务包',
    ),
) -> Response:
    plan = request.app.state.job_manager.get_plan(plan_id)
    if plan is None:
        raise HTTPException(status_code=404, detail=f'未找到方案: {plan_id}')
    if format == 'full':
        data_out = plan.model_dump(mode='json')
        fname = f'mission_plan_full_zu7_{plan_id}.json'
    else:
        data_out = build_team_handoff_json(plan, request.app.state.job_manager.base_cfg)
        fname = f'mission_handoff_zu7_{plan_id}.json'
    payload = json.dumps(data_out, ensure_ascii=False, indent=2)
    return Response(
        content=payload.encode('utf-8'),
        media_type='application/json; charset=utf-8',
        headers={'Content-Disposition': f'attachment; filename="{fname}"'},
    )


@router.get('/plans/{plan_id}/export/html', response_class=HTMLResponse, summary='导出甲方评审离线单文件 HTML 摘要报告')
def export_plan_html(plan_id: str, request: Request) -> HTMLResponse:
    plan = request.app.state.job_manager.get_plan(plan_id)
    if plan is None:
        raise HTTPException(status_code=404, detail=f'未找到方案: {plan_id}')
    html_str = generate_html_report(plan)
    return HTMLResponse(
        content=html_str,
        headers={'Content-Disposition': f'attachment; filename="mission_report_zu7_{plan_id}.html"'},
    )
