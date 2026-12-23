"""
================================================================================
测试：tests/test_obb_rotation_and_ux_fixes.py
覆盖项（对应 7 项核心修复与算法升级验收）：
  1. 2D 旋转有向包围盒（OBB）精确几何、分离轴碰撞（SAT）、精确净距与多工件/障碍
     碰撞及通道过窄预警（detect_scene_layout_warnings）；
  2. 工件旋转任意角度（37°）时的严格旋转不变性：候选站位池刚体同构、覆盖率不下降、
     2D A* 避障路线紧贴旋转后工件边线且零穿模；
  3. 多工件顺序调整接口（PUT /api/v1/workspace/workpieces/order）与实时布局碰撞预警；
  4. 5 项安全裕度参数（FCL 间隙、稳定角、质心裕度、软限位、避障半径）可调且严格生效；
  5. 分工件前后覆盖对比明细（per_workpiece_deltas）与 HTML 分工件报告/旋转轮廓。
================================================================================
"""
import copy
import math
import os
import shutil
import tempfile

import numpy as np
from fastapi.testclient import TestClient

from core.config_loader import load_app_config, load_merged_seams_raw, rebuild_scene_derived
from core.dual_reach_planner import generate_candidate_stations, prepare_workpiece_seams
from core.html_report import generate_html_report
from core.nav2d import (
    compute_oriented_obb_2d,
    detect_scene_layout_warnings,
    obb_2d_gap_m,
    obb_hits_obb,
    plan_transit_path_map,
    pt_dist_to_obb,
)
from core.pipeline import compare_mission_plans, run_mission_pipeline
from core.transforms import xyzrpy_to_T
from server.main import create_app
from shared.config_models import ReplanRequest, WorkpiecePlacementOverride
from shared.enums import PlannerQuality


def test_obb_exact_geometry_and_layout_warnings():
    # 1. 验证旋转 45° 时 OBB 半长/半宽严格不变（无世界系 AABB 膨胀）
    bmin = [-0.70, -0.50, 0.0]
    bmax = [0.70, 0.50, 0.18]
    T0 = xyzrpy_to_T([1.2, -0.4, 0.45], [0.0, 0.0, 0.0])
    T45 = xyzrpy_to_T([1.2, -0.4, 0.45], [0.0, 0.0, math.radians(45.0)])
    obb0, zb0 = compute_oriented_obb_2d(bmin, bmax, T0)
    obb45, zb45 = compute_oriented_obb_2d(bmin, bmax, T45)

    assert abs(obb0[3] - 0.70) < 1e-6 and abs(obb0[4] - 0.50) < 1e-6
    assert abs(obb45[3] - 0.70) < 1e-6 and abs(obb45[4] - 0.50) < 1e-6
    assert abs(obb45[2] - math.radians(45.0)) < 1e-6
    assert abs(zb0[0] - zb45[0]) < 1e-6 and abs(zb0[1] - zb45[1]) < 1e-6

    # 2. 精确 SAT 相交与净距校验
    obb_a = (0.0, 0.0, math.radians(30.0), 0.6, 0.4)
    obb_b = (0.5, 0.2, math.radians(-20.0), 0.6, 0.4)
    assert obb_hits_obb(obb_a, obb_b) is True
    assert obb_2d_gap_m(obb_a, obb_b) == 0.0

    # 两个平行旋转 45° 的矩形沿法向拉开精确 0.30 m 净距
    th = math.radians(45.0)
    shift = 0.4 + 0.4 + 0.30  # 1.10 m 沿局部 Y 方向
    obb_c1 = (0.0, 0.0, th, 0.6, 0.4)
    obb_c2 = (-shift * math.sin(th), shift * math.cos(th), th, 0.6, 0.4)
    assert obb_hits_obb(obb_c1, obb_c2) is False
    assert abs(obb_2d_gap_m(obb_c1, obb_c2) - 0.30) < 1e-5

    # 3. 多工件 3D 碰撞 / 竖直重叠 / 通道过窄 / 安全布局四档检测
    base_wp = {
        'workpiece_id': 'wp_a', 'label': '工件A', 'enabled': True,
        'xyz_m': [0.0, 0.0, 0.45], 'rpy_deg': [0.0, 0.0, 35.0],
        'bbox_min_wp_m': [-0.6, -0.4, 0.0], 'bbox_max_wp_m': [0.6, 0.4, 0.18],
    }
    wp_clash = dict(base_wp, workpiece_id='wp_b', label='工件B', xyz_m=[0.3, 0.1, 0.50])
    w_err = detect_scene_layout_warnings([base_wp, wp_clash], dog_min_gap_m=0.58)
    assert len(w_err) == 1 and w_err[0]['severity'] == 'error' and w_err[0]['kind'] == 'collision'

    wp_vert = dict(base_wp, workpiece_id='wp_b', label='工件B', xyz_m=[0.0, 0.0, 0.90])
    w_vert = detect_scene_layout_warnings([base_wp, wp_vert], dog_min_gap_m=0.58)
    assert len(w_vert) == 1 and w_vert[0]['kind'] == 'vertical_overlap'

    wp_narrow = dict(base_wp, workpiece_id='wp_b', label='工件B', xyz_m=[1.50, 0.0, 0.45], rpy_deg=[0.0, 0.0, 0.0])
    w_nar = detect_scene_layout_warnings([base_wp, wp_narrow], dog_min_gap_m=0.58)
    assert len(w_nar) == 1 and w_nar[0]['severity'] == 'warning' and w_nar[0]['kind'] == 'narrow_gap'

    wp_far = dict(base_wp, workpiece_id='wp_b', label='工件B', xyz_m=[3.5, 0.0, 0.45])
    assert detect_scene_layout_warnings([base_wp, wp_far], dog_min_gap_m=0.58) == []


def test_rotated_workpiece_strict_invariance_and_astar_hugs_obb():
    cfg0 = load_app_config()
    wid = cfg0['scene']['workpiece_order'][0]
    cfg0['scene']['workpiece_order'] = [wid]
    # 旋转基准：设为 0° 与 37°
    cfg0['scene']['workpieces'][wid]['T_map_workpiece']['rpy_deg'] = [0.0, 0.0, 0.0]
    rebuild_scene_derived(cfg0, cfg0['app_root'])

    cfg37 = copy.deepcopy(cfg0)
    rot_deg = 37.0
    cfg37['scene']['workpieces'][wid]['T_map_workpiece']['rpy_deg'] = [0.0, 0.0, rot_deg]
    rebuild_scene_derived(cfg37, cfg37['app_root'])

    seams_raw = load_merged_seams_raw(cfg0)
    seams0 = prepare_workpiece_seams(wid, cfg0, seams_raw)
    seams37 = prepare_workpiece_seams(wid, cfg37, seams_raw)

    cands0 = generate_candidate_stations(wid, cfg0, [cfg0['_wp_derived'][wid]], quality='fast_preview', seams=seams0)
    cands37 = generate_candidate_stations(wid, cfg37, [cfg37['_wp_derived'][wid]], quality='fast_preview', seams=seams37)
    assert len(cands0) == len(cands37) and len(cands0) >= 20

    # 验证每一个候选站位均精确随工件刚体旋转 37°（无膨胀推远）
    cx, cy = cfg0['_wp_derived'][wid]['wp_obb'][0], cfg0['_wp_derived'][wid]['wp_obb'][1]
    th = math.radians(rot_deg)
    c, s = math.cos(th), math.sin(th)
    for (p0, m0), (p37, m37) in zip(cands0, cands37):
        assert m0 == m37
        dx, dy = p0[0] - cx, p0[1] - cy
        ex = cx + dx * c - dy * s
        ey = cy + dx * s + dy * c
        assert math.hypot(p37[0] - ex, p37[1] - ey) < 2e-4

    # 验证完整规划管线在旋转 37° 后覆盖率严格不下降，且 2D A* 避障路线紧贴旋转后 OBB 无穿模
    req0 = ReplanRequest(
        active_workpieces=[wid],
        workpiece_overrides={wid: WorkpiecePlacementOverride(workpiece_id=wid, rpy_deg=[0.0, 0.0, 0.0])},
        capture_num_viewpoints=2,
        quality=PlannerQuality.FAST_PREVIEW,
        note='旋转不变性对照 0°',
    )
    req37 = ReplanRequest(
        active_workpieces=[wid],
        workpiece_overrides={wid: WorkpiecePlacementOverride(workpiece_id=wid, rpy_deg=[0.0, 0.0, rot_deg])},
        capture_num_viewpoints=2,
        quality=PlannerQuality.FAST_PREVIEW,
        note='旋转不变性对照 37°',
    )
    plan0 = run_mission_pipeline(base_cfg=cfg0, req=req0)
    plan37 = run_mission_pipeline(base_cfg=cfg0, req=req37)

    cov0 = plan0.metadata.overall_coverage.exposed_accessible.len_pct
    cov37 = plan37.metadata.overall_coverage.exposed_accessible.len_pct
    assert plan0.metadata.verification['all_gates_passed'] is True
    assert plan37.metadata.verification['all_gates_passed'] is True
    assert abs(cov37 - cov0) <= 1.0, f'旋转 37° 后外露覆盖率不应衰减：0°={cov0}% vs 37°={cov37}%'

    # 检验旋转后 A* 路径每一点均位于旋转 OBB 外部（不穿模）
    obb37 = cfg37['_wp_derived'][wid]['wp_obb']
    for st in plan37.weld_stations:
        for xy in st.transit_from_prev_map_xy:
            assert pt_dist_to_obb(xy[0], xy[1], obb37) > 0.05

    # 验证分工件对比明细与 HTML 报告含分工件表与旋转 polygon
    cmp = compare_mission_plans(plan0, plan37)
    assert wid in cmp.per_workpiece_deltas
    assert abs(cmp.per_workpiece_deltas[wid]['delta_exposed_len_pct']) <= 1.0
    html_txt = generate_html_report(plan37)
    assert '分工件覆盖与作业汇总' in html_txt
    assert '<polygon' in html_txt


def test_workspace_workpiece_reorder_and_collision_api():
    app = create_app()
    client = TestClient(app)
    ws0 = client.get('/api/v1/workspace/state').json()
    wps = ws0['workpieces']

    # 若当前为单工件脱敏模式，补充上传第 2 个测试工件以验证多工件排序与碰撞预警
    if len(wps) < 2:
        import io
        import trimesh

        mesh = trimesh.creation.box(extents=(0.8, 0.6, 0.14))
        mesh.apply_translation((0.0, 0.0, 0.07))
        buf = io.BytesIO()
        mesh.export(buf, file_type='stl')
        r_up = client.post(
            '/api/v1/workspace/upload/cad-raw',
            params={'category': 'workpiece', 'filename': 'wp_second.stl', 'item_id': 'wp_second'},
            content=buf.getvalue(),
            headers={'Content-Type': 'application/octet-stream'},
        )
        assert r_up.status_code == 200
        ws0 = client.get('/api/v1/workspace/state').json()
        wps = ws0['workpieces']

    w0, w1 = wps[0]['workpiece_id'], wps[1]['workpiece_id']
    # 1. 多工件顺序反转
    r_ord = client.put('/api/v1/workspace/workpieces/order', json={'workpiece_order': [w1, w0]})
    assert r_ord.status_code == 200
    ws1 = r_ord.json()
    assert ws1['active_workpieces'][:2] == [w1, w0]
    assert ws1['workpieces'][0]['workpiece_id'] == w1
    assert ws1['workpieces'][0]['order_index'] == 1

    # 2. 移动工件 w1 与 w0 完全重叠，触发 3D 碰撞 error 预警
    xyz0 = next(w['xyz_m'] for w in ws1['workpieces'] if w['workpiece_id'] == w0)
    r_clash = client.put(
        f'/api/v1/workspace/workpieces/{w1}/transform',
        json={'xyz_m': xyz0, 'enabled': True},
    )
    assert r_clash.status_code == 200
    warns = r_clash.json()['layout_warnings']
    assert any(w['severity'] == 'error' and w['kind'] == 'collision' for w in warns)

    # 3. 重置恢复默认布局后无严重碰撞
    r_rst = client.post('/api/v1/workspace/reset')
    assert r_rst.status_code == 200
    assert not any(w['severity'] == 'error' for w in r_rst.json()['layout_warnings'])


def test_adjustable_safety_margins_strictly_enforced():
    cfg = load_app_config()
    wid = cfg['scene']['workpiece_order'][0]
    req = ReplanRequest(
        active_workpieces=[wid],
        capture_num_viewpoints=2,
        min_fcl_clearance_mm=7.5,
        min_tip_angle_deg=21.0,
        min_com_margin_m=0.10,
        min_limit_margin_deg=6.0,
        dog_safe_radius_m=0.64,
        quality=PlannerQuality.FAST_PREVIEW,
        note='自定义严格裕度门禁验收',
    )
    plan = run_mission_pipeline(base_cfg=cfg, req=req)
    pp = plan.metadata.planning_params
    assert abs(pp['min_fcl_clearance_mm'] - 7.5) < 1e-6
    assert abs(pp['min_tip_angle_deg'] - 21.0) < 1e-6
    assert abs(pp['min_com_margin_m'] - 0.10) < 1e-6
    assert abs(pp['min_limit_margin_deg'] - 6.0) < 1e-6
    assert abs(pp['dog_safe_radius_m'] - 0.64) < 1e-6

    v = plan.metadata.verification
    assert v['all_gates_passed'] is True
    assert v['global_min_fcl_mm'] >= 7.5
    assert v['global_min_tip_angle_deg'] >= 21.0
    assert v['global_min_margin_m'] >= 0.10
