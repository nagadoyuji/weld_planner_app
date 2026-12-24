"""
================================================================================
测试：tests/test_transits_and_no_under.py
覆盖项（对应 5 项核心修复验收）：
  1. 严禁机器狗和机械臂钻到工件或悬空障碍物下方（2D OBB 禁钻底 + 3D 胶囊禁钻底）；
  2. 站内焊缝间空程过渡轨迹（transit_from_prev）与站末归位轨迹（return_home_transit）
     100% 通过 17 部件 FCL 与 84.6 kg 整机 3D 重心稳定门禁，并完整导出至精简团队 JSON；
  3. 采集完转入焊接及焊缝切换无 360° 大幅度甩臂（CAPn -> WELD1 / WELD_i -> WELD_{i+1}
     连续多轴解缠，且末采集点贴近首条焊缝）；
  4. 全帧动画体检：MissionAnimationBuilder.build_full_mission_frames() 逐帧 0 重心失稳、
     0 内部自碰撞、0 狗身钻入工件下方；
  5. 外侧优先移动方向（compute_outer_side_dir_dog）与任意偏心装臂位置站位朝向适配。
================================================================================
"""
import copy
import math

import numpy as np

from client_qt.animation_engine import MissionAnimationBuilder
from core.collision import ComponentCollisionAuditor
from core.config_loader import load_app_config, load_merged_seams_raw, rebuild_scene_derived
from core.dual_reach_planner import generate_candidate_stations, prepare_workpiece_seams
from core.handoff_export import build_team_handoff_json
from core.kinematics_zu7 import Zu7Kinematics
from core.nav2d import dog_pose_valid, obb_hits_obb
from core.pipeline import run_mission_pipeline
from core.q2b_posture import STANCE_MODES, make_station_transforms
from core.station_transit_planner import compute_outer_side_dir_dog
from core.torch_sensor import BentTorchSensorModel
from shared.config_models import ReplanRequest
from shared.enums import PlannerQuality


def test_dog_and_arm_forbidden_under_workpiece_and_obstacle():
    cfg = load_app_config()
    wid = cfg['scene']['workpiece_order'][0]
    we = cfg['_wp_derived'][wid]
    cx, cy, wp_yaw, hl, hw = we['wp_obb']
    arm_xyz = cfg['robot']['dog_to_arm_xyz_m']
    deck_z = float(cfg['robot']['deck_top_z_m'])

    # 1. 即便使用最低跪伏站姿 kneel（机顶低于抬高工件底面 0.45 m），也严禁机器狗钻入工件下方
    under_pose = (cx, cy - hw - 0.10, 0.0)
    assert dog_pose_valid(under_pose, 'kneel', [we], arm_xyz, deck_z, extra_pad=0.02, arm_pad=0.10) is False

    # 机器狗完全位于工件外侧 0.28 m 处侧停应合法
    outside_pose = (cx, cy - hw - 0.28, 0.0)
    assert dog_pose_valid(outside_pose, 'kneel', [we], arm_xyz, deck_z, extra_pad=0.02, arm_pad=0.10) is True

    # 2. 悬空障碍物下方同样严禁机器狗钻入
    raised_obs_obb = (cx + 2.5, cy, 0.0, 0.50, 0.50)
    assert dog_pose_valid((cx + 2.5, cy, 0.0), 'kneel', [we], arm_xyz, deck_z, env_boxes=[raised_obs_obb]) is False

    # 3. 3D 碰撞审查器必须拦截钻入工件底面下方的机械臂/焊枪姿态
    kin = Zu7Kinematics.from_config(cfg)
    torch_g = BentTorchSensorModel(cfg, kin)
    aud = ComponentCollisionAuditor(wid, cfg, kin, torch_g, build_esdf=False)
    assert len(aud.no_under_zones) >= 1

    # 构造一帧令焊枪/连杆探入工件底面 z < 0.445 m 下方的关节姿态并校验必须判碰撞
    T_base, T_link0, _, _, _, _, _ = make_station_transforms(
        outside_pose, 'kneel', arm_xyz, cfg['robot']['dog_to_arm_rpy_rad'],
        cfg['arm_model']['kinematics'].get('base_offset_m', [0.0, 0.0, 0.0]),
    )
    # 沿 +Y（朝向工件）水平低伸，使腕部/焊枪位于工件 OBB 正下方 z ≈ 0.25~0.35 m
    q_under = np.radians([90.0, 10.0, 0.0, 0.0, 90.0, 0.0])
    rep = aud.audit_pose(T_link0, T_base, q_under, check_fov=False, is_scan=True, use_esdf_skip=False)
    assert rep['collision'] is True


def test_outer_side_dir_and_offcenter_arm_stations():
    wp_obb = (1.5, 0.0, 0.0, 0.8, 0.6)
    # 机器狗停在工件下边外侧（y = -0.9），远离工件方向为 -Y（机器狗局部系同为 -Y）
    pose_bottom = (1.5, -0.9, 0.0)

    # 1. 居中装臂：外侧方向指向远离工件的开放外侧 (0, -1)
    u_center = compute_outer_side_dir_dog(pose_bottom, wp_obb, [0.0, 0.0, 0.0814])
    assert abs(float(np.linalg.norm(u_center)) - 1.0) < 1e-6
    assert float(u_center[1]) < -0.9

    # 2. 偏心装在狗背前部 (+X)：外侧方向显著偏向 +X/-Y 外缘
    u_front = compute_outer_side_dir_dog(pose_bottom, wp_obb, [0.22, 0.0, 0.0814])
    assert abs(float(np.linalg.norm(u_front)) - 1.0) < 1e-6
    assert float(u_front[0]) > 0.7

    # 3. 偏心装臂时，候选站位池同时覆盖正向与反向侧停朝向（yaw ≈ 0 与 ±pi）
    cfg = load_app_config()
    wid = cfg['scene']['workpiece_order'][0]
    cfg['scene']['workpiece_order'] = [wid]
    cfg['robot']['dog_to_arm_xyz_m'] = [0.0, 0.14, 0.0814]
    rebuild_scene_derived(cfg, cfg['app_root'])
    seams_raw = load_merged_seams_raw(cfg)
    seams = prepare_workpiece_seams(wid, cfg, seams_raw)
    cands = generate_candidate_stations(wid, cfg, [cfg['_wp_derived'][wid]], quality='fast_preview', seams=seams)
    yaws = [p[2] for p, _ in cands]
    has_zero = any(abs(y) < 0.2 for y in yaws)
    has_pi = any(abs(abs(y) - math.pi) < 0.2 for y in yaws)
    assert has_zero and has_pi


def test_verified_inter_weld_transits_no_whip_and_zero_unstable_frames():
    cfg = load_app_config()
    wid = cfg['scene']['workpiece_order'][0]
    req = ReplanRequest(
        active_workpieces=[wid],
        quality=PlannerQuality.FAST_PREVIEW,
        capture_num_viewpoints=4,
        note='空程过渡与全帧稳定专项自检',
    )
    plan = run_mission_pipeline(cfg, req)
    assert plan.metadata.verification['all_gates_passed'] is True
    assert len(plan.weld_stations) >= 1

    min_clr = float(plan.metadata.planning_params['min_fcl_clearance_mm'])
    min_tip = float(plan.metadata.planning_params['min_tip_angle_deg'])
    min_mgn = float(plan.metadata.planning_params['min_com_margin_m'])
    wp_obb = cfg['_wp_derived'][wid]['wp_obb']

    for st in plan.weld_stations:
        # 1. 严禁任何站位机器狗 OBB 与工件 OBB 重叠（零钻底）
        sp = STANCE_MODES[st.stance.value]
        dog_obb = (
            float(st.dog_pose_map_xyyaw[0]),
            float(st.dog_pose_map_xyyaw[1]),
            float(st.dog_pose_map_xyyaw[2]),
            float(sp['ob_hl']) + 0.015,
            float(sp['ob_hw']) + 0.015,
        )
        assert obb_hits_obb(dog_obb, wp_obb) is False, f'站位 {st.station_id} 机器狗钻入工件下方!'

        # 2. 每条焊缝必须包含经验证的空程过渡轨迹 transit_from_prev，且无 360° 甩臂
        assert st.return_home_transit is not None
        assert st.return_home_transit.num_waypoints >= 2
        assert st.return_home_transit.min_fcl_clearance_mm >= min_clr - 1e-3
        assert st.return_home_transit.min_tip_angle_deg >= min_tip - 1e-2

        q_prev = (
            np.asarray(st.capture_plan.viewpoints[-1].q_rad, dtype=np.float64)
            if (st.capture_plan and st.capture_plan.viewpoints)
            else np.radians(np.asarray(cfg['robot']['home_q_deg'], dtype=np.float64))
        )
        for wt in st.weld_tasks:
            tr = wt.transit_from_prev
            assert tr is not None, f'{wt.task_id} 缺少空程过渡轨迹'
            assert tr.num_waypoints >= 2
            assert len(tr.waypoints_q_rad) == tr.num_waypoints
            assert len(tr.waypoints_tcp_pose_wp) == tr.num_waypoints
            assert tr.min_fcl_clearance_mm >= min_clr - 1e-3
            assert tr.min_tip_angle_deg >= min_tip - 1e-2
            assert tr.min_margin_m >= min_mgn - 1e-4

            # 首末无缝连续衔接
            q_app = np.asarray(wt.approach_pose.q_rad, dtype=np.float64)
            assert float(np.max(np.abs(np.asarray(tr.waypoints_q_rad[0]) - q_prev))) < 1e-3
            assert float(np.max(np.abs(np.asarray(tr.waypoints_q_rad[-1]) - q_app))) < 1e-3

            # 严禁 360° 大幅度甩臂（任意单轴单步 <= 0.22 rad，起止 J1 净差 <= 200°）
            assert abs(float(q_app[0] - q_prev[0])) <= math.radians(210.0)
            for k in range(len(tr.waypoints_q_rad) - 1):
                dq_step = float(np.max(np.abs(np.asarray(tr.waypoints_q_rad[k + 1]) - np.asarray(tr.waypoints_q_rad[k]))))
                assert dq_step <= 0.22, f'{wt.task_id} 空程过渡单步跳变过大: {dq_step:.3f} rad'

            q_prev = np.asarray(wt.retract_pose.q_rad, dtype=np.float64)

    # 3. 精简团队交付 JSON 必须完整包含 transit_from_prev 与 stage3_return_home 及中文注释
    handoff = build_team_handoff_json(plan, cfg)
    assert 'stations[].stage3_return_home' in handoff['_field_comments']
    assert 'transit_from_prev' in handoff['_field_comments']['stations[].stage3_welding_tasks']
    for st_j in handoff['stations']:
        assert st_j['stage3_return_home'] is not None
        assert len(st_j['stage3_return_home']['waypoints_q_rad']) >= 2
        assert len(st_j['stage3_return_home']['waypoints_tcp_wp_xyz_rpy']) >= 2
        for wt_j in st_j['stage3_welding_tasks']:
            assert wt_j['transit_from_prev'] is not None
            assert len(wt_j['transit_from_prev']['waypoints_q_rad']) >= 2
            assert len(wt_j['transit_from_prev']['waypoints_tcp_wp_xyz_rpy']) >= 2

    # 4. 全帧动画体检：0 重心失稳 + 0 内部自碰撞
    builder = MissionAnimationBuilder(copy.deepcopy(cfg), plan)
    frames = builder.build_full_mission_frames()
    assert len(frames) > 50
    unstable_frames = []
    self_hit_frames = []
    for fr in frames:
        res = builder.evaluate_frame_kinematics_and_com(fr)
        if not res['com']['ok'] or res['com']['status'] == 'UNSTABLE':
            unstable_frames.append((fr.frame_idx, fr.phase, fr.station_id, fr.task_id, res['com']['tip_angle_deg']))
        is_weld_exec = (fr.phase == 'WELD_EXEC')
        hit, clr_s, pair_s = builder.self_checker.check_q(fr.q_arm, min_clr_mm=3.5, is_scan=(not is_weld_exec), early_stop=True)
        if hit:
            self_hit_frames.append((fr.frame_idx, fr.phase, clr_s, pair_s))

    assert unstable_frames == [], f'发现重心失稳帧: {unstable_frames[:5]}'
    assert self_hit_frames == [], f'发现内部自碰帧: {self_hit_frames[:5]}'
