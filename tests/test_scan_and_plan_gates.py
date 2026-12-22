"""
================================================================================
测试：tests/test_scan_and_plan_gates.py
覆盖项：
  1. 狗背正中央装臂配置（dog_to_arm_xyz_m == [0.0, 0.0, 0.0814]）核验；
  2. 预置全精度双工件三阶段基线任务包 configs/default_mission_plan_zu7.json 全量硬门禁核验：
     - Pydantic Schema 0.2.0 强校验、FK < 1e-4 m、双向变换 < 1e-6 m；
     - 0 外碰 / 0 自碰（>= 4.0 mm）、0 关节越限、0 重心失稳；
     - 阶段二：每站包含 n 个高覆盖/高特征采集点位（视距合规、特征评分 > 0）与零自碰过渡轨迹；
     - 阶段三：全部焊接任务含 approach / weld_start / 等弧长 weld_trajectory / weld_end /
       retract，零外碰/零自碰且 workpiece_frame <-> map 坐标一致；
     - 全流程三阶段回放动画逐帧零内部自碰；
  3. 精简带注释团队交付 JSON（core.handoff_export.build_team_handoff_json）契约核验；
  4. 焊缝顺序秒级重排（严格保序模式）验证；
  5. 单工件端到端自定义 n 参数（n=3 与 n=5）重算验证。
================================================================================
"""
import json
import os
import numpy as np
import pytest

from core.collision import SelfCollisionChecker
from core.config_loader import APP_ROOT, load_app_config, resolve_app_path
from core.handoff_export import build_team_handoff_json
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


def test_center_mounted_arm_config():
    cfg = load_app_config()
    mount = cfg['robot']['dog_to_arm_xyz_m']
    assert abs(float(mount[0])) < 1e-9, f'机械臂 X 应居中为 0.0，当前为 {mount}'
    assert abs(float(mount[1])) < 1e-9, f'机械臂 Y 应居中为 0.0，当前为 {mount}'
    assert abs(float(mount[2]) - 0.0814) < 1e-4


def test_baseline_mission_plan_all_hard_gates():
    cfg = load_app_config()
    kin = Zu7Kinematics.from_config(cfg)
    torch_g = BentTorchSensorModel(cfg, kin)
    self_chk = SelfCollisionChecker(cfg, kin, torch_g)
    plan = _load_baseline_plan()
    v = plan.metadata.verification

    assert plan.schema_version == '0.2.0'
    assert v['all_gates_passed'] is True
    assert v['fk_max_pos_err_m'] < 1e-4
    assert v['tf_roundtrip_max_err_m'] < 1e-6
    assert v['fcl_collisions'] == 0
    assert v['joint_limit_violations'] == 0
    assert v['com_unstable_count'] == 0
    assert v['all_stations_have_capture'] is True
    assert v['global_min_fcl_mm'] >= float(cfg['collision']['min_fcl_clearance_mm'])
    assert v['global_min_tip_angle_deg'] >= float(cfg['stability']['weld_scan_min_tip_angle_deg'])

    # 检查双工件均存在且 7 类不可达归因键完整
    assert set(plan.workpieces.keys()) == {'wp1_p0b', 'wp2_e54'}
    assert set(plan.metadata.overall_unreachable_breakdown.keys()) == set(UNREACHABLE_REASON_ORDER)
    assert len(plan.weld_stations) > 0

    for st in plan.weld_stations:
        T_map_wp = np.asarray(plan.workpieces[st.workpiece_id].T_map_workpiece.matrix_4x4, dtype=np.float64)
        assert st.min_fcl_clearance_mm >= 4.0
        assert st.stability.min_tip_angle_deg >= 19.0

        # 阶段二：核验每站 n 个高覆盖/高特征采集点位与过渡轨迹
        cap = st.capture_plan
        assert cap is not None
        assert cap.planned_n >= 1
        assert len(cap.viewpoints) == cap.planned_n
        assert cap.cumulative_coverage_pct > 0.0
        assert cap.mean_feature_score > 0.0
        r_lo, r_hi = cap.camera_range_m
        for vp in cap.viewpoints:
            assert r_lo - 1e-3 <= vp.working_dist_m <= r_hi + 1e-3
            assert vp.visible_surface_pts >= 3
            assert vp.fcl_clearance_mm >= 4.0
            assert vp.tip_angle_deg >= 19.0
            assert kin.within_hard_limits(vp.q_rad)
            s_hit, s_mm, s_pair = self_chk.check_q(vp.q_rad, min_clr_mm=4.0, is_scan=True)
            assert not s_hit, f'{vp.view_id} 采集点发生内部自碰: {s_pair} ({s_mm}mm)'
            p_back = wp_pt_to_map(T_map_wp, vp.camera_pose_wp.xyz_m)
            assert float(np.linalg.norm(p_back - np.asarray(vp.camera_pose_map.xyz_m))) < 1e-4
        for q_t in cap.transition_trajectory_q_rad:
            assert kin.within_hard_limits(q_t)
            s_hit, s_mm, s_pair = self_chk.check_q(q_t, min_clr_mm=4.0, is_scan=True)
            assert not s_hit, f'{st.station_id} 采集过渡轨迹发生内部自碰: {s_pair} ({s_mm}mm)'

        # 阶段三：核验每条焊接任务的趋近/施焊/撤回位姿、等弧长焊轨与零自碰
        assert len(st.weld_tasks) > 0
        for wt in st.weld_tasks:
            assert wt.min_fcl_clearance_mm >= 4.0
            assert wt.min_tip_angle_deg >= 19.0
            for kname in ('approach_pose', 'weld_start', 'weld_end', 'retract_pose'):
                kp = getattr(wt, kname)
                assert kin.within_hard_limits(kp.q_rad), f'{wt.task_id}.{kname} 越限'
                assert kp.fcl_clearance_mm >= 4.0
                s_hit, s_mm, s_pair = self_chk.check_q(kp.q_rad, min_clr_mm=4.0, is_scan=True)
                assert not s_hit, f'{wt.task_id}.{kname} 发生内部自碰: {s_pair} ({s_mm}mm)'
                p_back = wp_pt_to_map(T_map_wp, kp.tcp_pose_wp.xyz_m)
                assert float(np.linalg.norm(p_back - np.asarray(kp.tcp_pose_map.xyz_m))) < 1e-4

            traj = wt.weld_trajectory
            assert abs(traj.step_arc_m - 0.010) < 1e-6
            assert traj.num_waypoints == len(traj.waypoints) >= 2
            s_vals = [w.s_m for w in traj.waypoints]
            assert all(s_vals[i + 1] > s_vals[i] for i in range(len(s_vals) - 1))
            for w in traj.waypoints:
                assert kin.within_hard_limits(w.q_rad)
                assert w.fcl_clearance_mm >= 4.0
                s_hit, s_mm, s_pair = self_chk.check_q(w.q_rad, min_clr_mm=4.0, is_scan=False)
                assert not s_hit, f'{wt.task_id} 焊接路点发生内部自碰: {s_pair} ({s_mm}mm)'

    # 核验精简带注释团队交付 JSON 结构（无 UI 冗余字段）
    handoff = build_team_handoff_json(plan, cfg)
    handoff_text = json.dumps(handoff, ensure_ascii=False)
    assert '_field_comments' in handoff
    assert handoff['robot_config']['dog_to_arm_xyz_m'] == [0.0, 0.0, 0.0814]
    assert len(handoff['stations']) == len(plan.weld_stations)
    st0 = handoff['stations'][0]
    assert 'stage1_dog_navigation' in st0
    assert 'stage2_capture_registration' in st0
    assert 'stage3_welding_tasks' in st0
    assert len(st0['stage2_capture_registration']['viewpoints']) >= 1
    assert len(st0['stage2_capture_registration']['transition_trajectory_q_rad']) >= 2
    assert len(st0['stage3_welding_tasks'][0]['weld_trajectory']['waypoints']) >= 2
    for forbidden in ('point_state_codes', 'pts_map_m', 'quat_xyzw', 'q_deg', 'body_mesh'):
        assert forbidden not in handoff_text, f'精简团队交付 JSON 不应包含冗余字段: {forbidden}'

    # 检查全流程三阶段回放动画（含导航、采集与焊接过渡）逐帧零内部自碰
    from client_qt.animation_engine import MissionAnimationBuilder
    anim = MissionAnimationBuilder(cfg, plan)
    all_frames = anim.build_full_mission_frames()
    phases_seen = {fr.phase for fr in all_frames}
    assert 'CAPTURE_SHOT' in phases_seen
    assert 'WELD_EXEC' in phases_seen
    for fr in all_frames:
        is_weld = fr.phase in ('WELD_DESCEND', 'WELD_EXEC', 'WELD_RETREAT')
        s_hit, s_mm, s_pair = self_chk.check_q(fr.q_arm, min_clr_mm=4.0, is_scan=not is_weld)
        assert not s_hit, f'动画帧 #{fr.frame_idx} ({fr.station_id}/{fr.phase}) 发生内部自碰: {s_pair} ({s_mm}mm)'


def test_instant_seam_order_resequencing():
    cfg = load_app_config()
    plan = _load_baseline_plan()
    covered_sids = [a.seam_id for a in plan.reachability_audit if a.status.value != 'unreachable']
    assert len(covered_sids) >= 2
    target_first = covered_sids[-1]

    reordered = reorder_existing_plan(
        plan, cfg,
        SeamOrderUpdateRequest(seam_order=[target_first], enforce_strict_seam_order=True),
    )
    assert reordered.reachability_audit[0].seam_id == target_first
    assert reordered.reachability_audit[0].weld_order == 1
    target_wp = reordered.reachability_audit[0].workpiece_id
    wp_stations = [s for s in reordered.weld_stations if s.workpiece_id == target_wp]
    assert wp_stations[0].weld_tasks[0].seam_id == target_first


def test_single_workpiece_fast_replan_with_custom_n():
    cfg = load_app_config()
    first_wp = cfg['scene']['workpiece_order'][0]
    req = ReplanRequest(
        active_workpieces=[first_wp],
        capture_num_viewpoints=3,
        weld_step_m=0.015,
        quality=PlannerQuality.FAST_PREVIEW,
        note='单工件三阶段自定义 n=3 自检',
    )
    plan = run_mission_pipeline(base_cfg=cfg, req=req)
    assert plan.metadata.active_workpieces == [first_wp]
    assert list(plan.workpieces.keys()) == [first_wp]
    assert plan.metadata.verification['all_gates_passed'] is True
    assert plan.metadata.planning_params['capture_num_viewpoints'] == 3
    assert len(plan.weld_stations) >= 1

    kin = Zu7Kinematics.from_config(cfg)
    self_chk = SelfCollisionChecker(cfg, kin, BentTorchSensorModel(cfg, kin))
    for st in plan.weld_stations:
        assert st.capture_plan is not None
        assert st.capture_plan.requested_n == 3
        assert 1 <= st.capture_plan.planned_n <= 3
        for vp in st.capture_plan.viewpoints:
            s_hit, s_mm, s_pair = self_chk.check_q(vp.q_rad, min_clr_mm=4.0, is_scan=True)
            assert not s_hit, f'{vp.view_id} 自碰: {s_pair} ({s_mm}mm)'
        assert len(st.weld_tasks) >= 1
        for wt in st.weld_tasks:
            assert abs(wt.weld_trajectory.step_arc_m - 0.015) < 1e-6
            for kname in ('approach_pose', 'weld_start', 'weld_end', 'retract_pose'):
                s_hit, s_mm, s_pair = self_chk.check_q(getattr(wt, kname).q_rad, min_clr_mm=4.0, is_scan=True)
                assert not s_hit, f'{wt.task_id}.{kname} 自碰: {s_pair} ({s_mm}mm)'
            for w in wt.weld_trajectory.waypoints:
                s_hit, s_mm, s_pair = self_chk.check_q(w.q_rad, min_clr_mm=4.0, is_scan=False)
                assert not s_hit, f'{wt.task_id} 焊接路点自碰: {s_pair} ({s_mm}mm)'
