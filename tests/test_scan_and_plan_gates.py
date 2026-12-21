"""
================================================================================
测试：tests/test_scan_and_plan_gates.py
覆盖项：
  1. 预置全精度双工件基线任务包 configs/default_mission_plan_zu7.json 的全量硬门禁核验：
     - Pydantic Schema 强校验、FK < 1e-4 m、双向变换 < 1e-6 m；
     - 0 碰撞（>= 4.0 mm）、0 关节越限、0 重心失稳、扫描 FOV 100% 有效；
     - 全部扫描轨迹严格等弧长 10 mm、含 4 个关键点位、主坐标 workpiece_frame 与 map 一致；
     - 严禁导出实机焊接执行轨迹，仅含 weld_reachability 判定结论；
  2. 焊缝顺序秒级重排（常规与严格模式）验证；
  3. 单工件快速重算（仅 wp1_p0b）端到端门禁验证。
================================================================================
"""
import json
import os
import numpy as np
import pytest

from core.collision import SelfCollisionChecker
from core.config_loader import APP_ROOT, load_app_config, resolve_app_path
from core.kinematics_zu7 import Zu7Kinematics
from core.pipeline import reorder_existing_plan, run_mission_pipeline
from core.torch_sensor import BentTorchSensorModel
from core.transforms import wp_pt_to_map
from shared.config_models import ReplanRequest, SeamOrderUpdateRequest
from shared.enums import PlannerQuality, UNREACHABLE_REASON_ORDER
from shared.mission_models import MissionPlan


def _load_baseline_plan() -> MissionPlan:
    p = resolve_app_path('configs/default_mission_plan_zu7.json', APP_ROOT)
    if not os.path.isfile(p):
        pytest.skip('当前干净仓库不含本地私有基线 JSON（configs/default_mission_plan_zu7.json），已跳过离线私有基线检查')
    with open(p, 'r', encoding='utf-8') as f:
        return MissionPlan.model_validate(json.load(f))


def test_baseline_mission_plan_all_hard_gates():
    cfg = load_app_config()
    kin = Zu7Kinematics.from_config(cfg)
    torch_g = BentTorchSensorModel(cfg, kin)
    self_chk = SelfCollisionChecker(cfg, kin, torch_g)
    plan = _load_baseline_plan()
    v = plan.metadata.verification

    assert v['all_gates_passed'] is True
    assert v['fk_max_pos_err_m'] < 1e-4
    assert v['tf_roundtrip_max_err_m'] < 1e-6
    assert v['fcl_collisions'] == 0
    assert v['joint_limit_violations'] == 0
    assert v['com_unstable_count'] == 0
    assert v['global_min_fcl_mm'] >= float(cfg['collision']['min_fcl_clearance_mm'])
    assert v['global_min_tip_angle_deg'] >= float(cfg['stability']['weld_scan_min_tip_angle_deg'])
    assert v['scan_fov_valid_rate_pct'] >= 99.9

    # 检查双工件均存在且 7 类不可达归因键完整
    assert set(plan.workpieces.keys()) == {'wp1_p0b', 'wp2_e54'}
    assert set(plan.metadata.overall_unreachable_breakdown.keys()) == set(UNREACHABLE_REASON_ORDER)
    assert len(plan.weld_stations) > 0

    for st in plan.weld_stations:
        T_map_wp = np.asarray(plan.workpieces[st.workpiece_id].T_map_workpiece.matrix_4x4, dtype=np.float64)
        assert st.min_fcl_clearance_mm >= 4.0
        assert st.stability.min_tip_angle_deg >= 19.0
        assert len(st.scan_tasks) > 0

        for task in st.scan_tasks:
            # 业务边界：严禁导出焊接轨迹字段，必须含焊接可达结论
            dumped = task.model_dump()
            assert 'weld_trajectory' not in dumped
            assert 'weld_waypoints' not in dumped
            assert task.weld_reachability.reachable is True
            assert task.weld_reachability.min_fcl_clearance_mm >= 4.0

            # 检查 4 个标准扫描关键点位均在关节硬限位内、无外部碰撞且无内部自碰撞
            for kname in ('ready_pose', 'scan_start', 'scan_end', 'retreat_pose'):
                kp = getattr(task.key_poses, kname)
                assert kin.within_hard_limits(kp.q_rad), f'{task.task_id}.{kname} 越限'
                assert kp.fcl_clearance_mm >= 4.0
                s_hit, s_mm, s_pair = self_chk.check_q(kp.q_rad, min_clr_mm=4.0, is_scan=True)
                assert not s_hit, f'{task.task_id}.{kname} 发生内部自碰: {s_pair} ({s_mm}mm)'
                # 核验 workpiece_frame -> map 坐标一致性
                p_back = wp_pt_to_map(T_map_wp, kp.sensor_pose_wp.xyz_m)
                assert float(np.linalg.norm(p_back - np.asarray(kp.sensor_pose_map.xyz_m))) < 1e-4

            # 检查等弧长 10 mm 采样与 FOV 覆盖及零内部自碰
            traj = task.scan_trajectory
            assert abs(traj.step_arc_m - 0.010) < 1e-6
            assert traj.num_waypoints == len(traj.waypoints) >= 2
            s_vals = [w.s_m for w in traj.waypoints]
            assert all(s_vals[i + 1] > s_vals[i] for i in range(len(s_vals) - 1))
            if len(s_vals) >= 2:
                ds = np.diff(s_vals)
                assert float(np.max(ds)) <= traj.step_arc_m + 1e-3
            for w in traj.waypoints:
                assert kin.within_hard_limits(w.q_rad)
                assert w.fcl_clearance_mm >= 4.0
                assert w.fov_visible is True
                s_hit, s_mm, s_pair = self_chk.check_q(w.q_rad, min_clr_mm=4.0, is_scan=True)
                assert not s_hit, f'{task.task_id} 扫描路点发生内部自碰: {s_pair} ({s_mm}mm)'

    # 检查全流程回放动画（含展臂、站内切缝与折叠收臂过渡）逐帧零内部自碰
    from client_qt.animation_engine import MissionAnimationBuilder
    anim = MissionAnimationBuilder(cfg, plan)
    all_frames = anim.build_full_mission_frames()
    assert len(all_frames) > 0
    for fr in all_frames:
        s_hit, s_mm, s_pair = self_chk.check_q(fr.q_arm, min_clr_mm=4.0, is_scan=True)
        assert not s_hit, f'动画帧 #{fr.frame_idx} ({fr.station_id}/{fr.phase}) 发生内部自碰: {s_pair} ({s_mm}mm)'


def test_instant_seam_order_resequencing():
    cfg = load_app_config()
    plan = _load_baseline_plan()
    # 选取一个已知有覆盖的焊缝置顶为 #1
    covered_sids = [a.seam_id for a in plan.reachability_audit if a.status.value != 'unreachable']
    assert len(covered_sids) >= 2
    target_first = covered_sids[-1]

    reordered = reorder_existing_plan(
        plan, cfg,
        SeamOrderUpdateRequest(seam_order=[target_first], enforce_strict_seam_order=True),
    )
    assert reordered.reachability_audit[0].seam_id == target_first
    assert reordered.reachability_audit[0].weld_order == 1
    # 严格模式下该焊缝所在工件的第一站首个任务必须就是 target_first
    target_wp = reordered.reachability_audit[0].workpiece_id
    wp_stations = [s for s in reordered.weld_stations if s.workpiece_id == target_wp]
    assert wp_stations[0].scan_tasks[0].seam_id == target_first


def test_single_workpiece_fast_replan_end_to_end():
    cfg = load_app_config()
    first_wp = cfg['scene']['workpiece_order'][0]
    req = ReplanRequest(
        active_workpieces=[first_wp],
        quality=PlannerQuality.FAST_PREVIEW,
        note='单工件快速自检',
    )
    plan = run_mission_pipeline(base_cfg=cfg, req=req)
    assert plan.metadata.active_workpieces == [first_wp]
    assert list(plan.workpieces.keys()) == [first_wp]
    assert plan.metadata.verification['all_gates_passed'] is True
    assert len(plan.weld_stations) >= 1
    assert len(plan.reachability_audit) >= 1
    kin = Zu7Kinematics.from_config(cfg)
    self_chk = SelfCollisionChecker(cfg, kin, BentTorchSensorModel(cfg, kin))
    for st in plan.weld_stations:
        for t in st.scan_tasks:
            for kname in ('ready_pose', 'scan_start', 'scan_end', 'retreat_pose'):
                s_hit, s_mm, s_pair = self_chk.check_q(getattr(t.key_poses, kname).q_rad, min_clr_mm=4.0, is_scan=True)
                assert not s_hit, f'{t.task_id}.{kname} 自碰: {s_pair} ({s_mm}mm)'
            for w in t.scan_trajectory.waypoints:
                s_hit, s_mm, s_pair = self_chk.check_q(w.q_rad, min_clr_mm=4.0, is_scan=True)
                assert not s_hit, f'{t.task_id} 扫描路点自碰: {s_pair} ({s_mm}mm)'
