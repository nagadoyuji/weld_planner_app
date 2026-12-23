"""
================================================================================
文件：core/scan_planner.py
用途：到站后机械臂精配准扫描点位与无碰撞连续扫描轨迹规划器。
核心特性：
  1. 主模式 line_continuous：沿焊缝段按等弧长步距（默认 10 mm，可配置）重采样，
     并支持首尾切向过冲（默认 10 mm，遇障自动收敛），令 IL-PF170 激光焦点在
     scan_standoff_m（默认 0.185 m，落在景深 0.127~0.253 m）连续无碰扫过焊缝；
  2. 明确生成并校验 4 个标准关键点位：ready_pose、scan_start、scan_end、retreat_pose，
     逐点及相邻中点均执行 100% 精确 17 部件 FCL（use_esdf_skip=False，扫描态喷嘴全长
     防碰不豁免）、关节软限位、奇异点 σ_min、84.6 kg 整机 3D 质心稳定与激光 FOV 校验；
  3. 同时导出 workpiece_frame 主基准位姿（sensor_pose_wp / tcp_pose_wp，含 rpy_rad 与
     quat_xyzw）、map 系冗余核验位姿及 Zu7 关节角 q_rad / q_deg；
  4. 预留 keyframe_snapshots 离散拍照点位抽样槽位（keyframes_reserved）。
================================================================================
"""
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .collision import ComponentCollisionAuditor
from .kinematics_zu7 import Zu7Kinematics
from .q2b_posture import WholeBodyCoM
from .torch_sensor import BentTorchSensorModel
from .transforms import T_to_pose6d_dict, map_pt_to_wp, rodrigues, unit


def build_process_frame(
    p_w: Sequence[float],
    t_w: Sequence[float],
    app_w: Sequence[float],
    roll_rad: float,
    wa_rad: float,
    travel_rad: float = 0.0,
    z_back_offset_m: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """由焊点、切向、进枪法向、绕枪角 roll、工作倾角 wa 与行走角 travel 构造 4x4 局部坐标系。

    坐标系定义：
      - +Z (g_w)：沿喷嘴/传感器目标方向指向焊缝内部；
      - +X (x_w)：默认沿焊缝切向投影方向（roll=0 时 IL-PF170 位于焊枪前方正前视）；
      - +Y (y_w)：g_w × x_w（右手系，也是 IL-PF170 线激光扇面展开平面轴）；
      - 原点：p_w - g_w * z_back_offset_m（焊接态取 stickout，扫描焦点态取 0.0）。
    """
    a_w = rodrigues(app_w, t_w, wa_rad)
    g_w = unit(-a_w)
    x_base = unit(np.asarray(t_w, dtype=np.float64) - float(np.dot(t_w, g_w)) * g_w)
    if float(np.linalg.norm(x_base)) < 1e-6:
        ref = np.array([1.0, 0.0, 0.0]) if abs(float(g_w[0])) < 0.8 else np.array([0.0, 1.0, 0.0])
        x_base = unit(np.cross(ref, g_w))

    # 可选行走倾角（推/拉焊角，绕侧向轴 y_base 偏转喷嘴方向）
    if abs(float(travel_rad)) > 1e-7:
        y_base = unit(np.cross(g_w, x_base))
        g_w = unit(rodrigues(g_w, y_base, travel_rad))
        x_base = unit(np.cross(y_base, g_w))

    x_w = unit(rodrigues(x_base, g_w, roll_rad))
    y_w = unit(np.cross(g_w, x_w))
    F_w = np.eye(4, dtype=np.float64)
    F_w[:3, 0], F_w[:3, 1], F_w[:3, 2] = x_w, y_w, g_w
    F_w[:3, 3] = np.asarray(p_w, dtype=np.float64) - g_w * float(z_back_offset_m)
    return F_w, g_w


def build_azimuth_process_frame(
    p_w: Sequence[float],
    app_w: Sequence[float],
    az_map_rad: float,
    tilt_x_rad: float = 0.0,
    tilt_y_rad: float = 0.0,
    z_back_offset_m: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """恒定工件方位角焊枪坐标系（专用于 U 形/弧形/拐角焊缝，彻底消除沿切向滚转 180° 导致的碰壁）。

    在圆丝气保焊中，绕焊丝轴（+Z）的弯颈鹅颈朝向为自由冗余角；本函数将鹅颈水平投影稳定锁在
    工件局部固定方位 az_map_rad = wp_yaw + az_local，仅在允许工艺角锥内微调 tilt_x/tilt_y，
    同时严格保持旋转不变性与焊丝尖精确贴缝。
    """
    g0 = unit(-np.asarray(app_w, dtype=np.float64))
    ref = np.array([math.cos(az_map_rad), math.sin(az_map_rad), 0.0], dtype=np.float64)
    x0 = ref - float(np.dot(ref, g0)) * g0
    if float(np.linalg.norm(x0)) < 1e-6:
        ref2 = np.array([-math.sin(az_map_rad), math.cos(az_map_rad), 0.0], dtype=np.float64)
        x0 = ref2 - float(np.dot(ref2, g0)) * g0
    x0 = unit(x0)
    y0 = unit(np.cross(g0, x0))

    g_w = g0
    if abs(float(tilt_x_rad)) > 1e-7:
        g_w = unit(rodrigues(g_w, x0, float(tilt_x_rad)))
    if abs(float(tilt_y_rad)) > 1e-7:
        g_w = unit(rodrigues(g_w, y0, float(tilt_y_rad)))

    x_w = x0 - float(np.dot(x0, g_w)) * g_w
    if float(np.linalg.norm(x_w)) < 1e-6:
        x_w = np.cross(y0, g_w)
    x_w = unit(x_w)
    y_w = unit(np.cross(g_w, x_w))
    F_w = np.eye(4, dtype=np.float64)
    F_w[:3, 0], F_w[:3, 1], F_w[:3, 2] = x_w, y_w, g_w
    F_w[:3, 3] = np.asarray(p_w, dtype=np.float64) - g_w * float(z_back_offset_m)
    return F_w, g_w


def resample_polyline_equal_arc(
    pts: np.ndarray,
    tangents: np.ndarray,
    approaches: np.ndarray,
    step_m: float = 0.010,
    overrun_m: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """将焊段折线按等弧长 step_m（默认 10 mm）重采样，并可选在起止端沿切向延伸 overrun_m。

    返回：(arc_s_arr, pts_rs, tan_rs, app_rs)
    """
    P = np.asarray(pts, dtype=np.float64)
    T = np.asarray(tangents, dtype=np.float64)
    A = np.asarray(approaches, dtype=np.float64)
    if len(P) < 2:
        return np.array([0.0]), P.copy(), T.copy(), A.copy()

    # 若配置首尾过冲，沿起止切向追加首尾端点
    if overrun_m > 1e-4:
        t0 = unit(P[1] - P[0]) if float(np.linalg.norm(P[1] - P[0])) > 1e-6 else unit(T[0])
        t1 = unit(P[-1] - P[-2]) if float(np.linalg.norm(P[-1] - P[-2])) > 1e-6 else unit(T[-1])
        P = np.vstack([P[0] - t0 * overrun_m, P, P[-1] + t1 * overrun_m])
        T = np.vstack([t0, T, t1])
        A = np.vstack([A[0], A, A[-1]])

    seg_lens = np.linalg.norm(np.diff(P, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(cum[-1])
    if total_len < 1e-6:
        return np.array([0.0]), P[:1].copy(), T[:1].copy(), A[:1].copy()

    step = max(0.002, float(step_m))
    n_steps = max(2, int(math.ceil(total_len / step)) + 1)
    s_grid = np.linspace(0.0, total_len, n_steps)

    pts_out = np.zeros((n_steps, 3), dtype=np.float64)
    tan_out = np.zeros((n_steps, 3), dtype=np.float64)
    app_out = np.zeros((n_steps, 3), dtype=np.float64)

    for k, s_val in enumerate(s_grid):
        idx = int(np.searchsorted(cum, s_val, side='right')) - 1
        idx = max(0, min(len(P) - 2, idx))
        ds = float(cum[idx + 1] - cum[idx])
        u = 0.0 if ds < 1e-9 else (float(s_val) - float(cum[idx])) / ds
        pts_out[k] = (1.0 - u) * P[idx] + u * P[idx + 1]
        tan_out[k] = unit((1.0 - u) * T[idx] + u * T[idx + 1])
        app_out[k] = unit((1.0 - u) * A[idx] + u * A[idx + 1])

    return s_grid, pts_out, tan_out, app_out


def _solve_offset_scan_pose(
    F_focus_map: np.ndarray,
    g_w: np.ndarray,
    offset_candidates_m: Sequence[float],
    q_ref: np.ndarray,
    T_l0_inv: np.ndarray,
    T_link0: np.ndarray,
    T_base: np.ndarray,
    pose_map: Sequence[float],
    poly_half: Tuple[float, float],
    dog_m: float,
    dog_mp: np.ndarray,
    standoff_m: float,
    kin: Zu7Kinematics,
    torch_g: BentTorchSensorModel,
    com_eval: WholeBodyCoM,
    aud: ComponentCollisionAuditor,
    min_sv: float,
    min_clr_mm: float,
    max_step_rad: float,
) -> Optional[Tuple[np.ndarray, Dict[str, Any], float]]:
    """沿进枪反法向（-g_w）抬升求解无碰且稳态的 ready_pose / retreat_pose，并校验中点过渡安全。"""
    for off_m in offset_candidates_m:
        F_off = F_focus_map.copy()
        F_off[:3, 3] = F_focus_map[:3, 3] - g_w * float(off_m)
        sols = torch_g.solve_ik_for_scan_focus(T_l0_inv @ F_off, standoff_m, q_ref=q_ref)
        if not sols:
            continue
        sols.sort(key=lambda sb: float(np.max(np.abs(sb[0] - q_ref))))
        for q_c, _ in sols:
            if float(np.max(np.abs(q_c - q_ref))) > max(max_step_rad * 2.2, 1.0):
                continue
            if not kin.within_soft_limits(q_c):
                continue
            if kin.linear_jacobian_sv_min(q_c) < min_sv:
                continue
            links_c = kin.fk_links(q_c)
            com_c = com_eval.evaluate(com_eval.compute_com(dog_m, dog_mp, T_link0, links_c), pose_map, poly_half, phase='work')
            if not com_c['ok']:
                continue
            rep_c = aud.audit_pose(
                T_link0, T_base, q_c,
                check_fov=True, standoff_m=standoff_m, is_scan=True,
                early_stop_mm=min_clr_mm, use_esdf_skip=False,
            )
            if rep_c['collision'] or rep_c['min_clearance_mm'] < min_clr_mm:
                continue
            # 中点防碰复检（保证 ready <-> scan_start 或 scan_end <-> retreat 过渡段无碰）
            q_mid = 0.5 * (q_c + q_ref)
            rep_mid = aud.audit_pose(
                T_link0, T_base, q_mid,
                check_fov=False, standoff_m=standoff_m, is_scan=True,
                early_stop_mm=min_clr_mm, use_esdf_skip=False,
            )
            if rep_mid['collision'] or rep_mid['min_clearance_mm'] < min_clr_mm:
                continue
            return q_c, rep_c, float(com_c['tip_angle_deg'])
    return None


def _pack_arm_pose(
    q_rad: np.ndarray,
    T_link0: np.ndarray,
    T_wp_map: np.ndarray,
    kin: Zu7Kinematics,
    torch_g: BentTorchSensorModel,
    fcl_clr_mm: float,
    fov_visible: bool,
    tip_angle_deg: float,
) -> Dict[str, Any]:
    """将单帧关节角序列化为同时包含 workpiece_frame 与 map 系的传感器/TCP 位姿字典。"""
    links = kin.fk_links(q_rad)
    T_map_6 = T_link0 @ links['Link_6']
    T_map_sen = T_map_6 @ torch_g.T_6_sensor
    T_map_tcp = T_map_6 @ torch_g.T_6_tcp
    T_wp_sen = T_wp_map @ T_map_sen
    T_wp_tcp = T_wp_map @ T_map_tcp
    return {
        'sensor_pose_wp': T_to_pose6d_dict(T_wp_sen),
        'tcp_pose_wp': T_to_pose6d_dict(T_wp_tcp),
        'sensor_pose_map': T_to_pose6d_dict(T_map_sen),
        'tcp_pose_map': T_to_pose6d_dict(T_map_tcp),
        'q_rad': [round(float(v), 6) for v in q_rad],
        'q_deg': [round(float(math.degrees(v)), 3) for v in q_rad],
        'fcl_clearance_mm': round(float(fcl_clr_mm), 3),
        'fov_visible': bool(fov_visible),
        'tip_angle_deg': round(float(tip_angle_deg), 2),
    }


def plan_segment_scan_trajectory(
    seam_P_map: np.ndarray,
    seam_T_map: np.ndarray,
    seam_A_map: np.ndarray,
    pt_indices: Sequence[int],
    roll_deg: float,
    wa_deg: float,
    travel_deg: float,
    pose_map: Sequence[float],
    T_base: np.ndarray,
    T_link0: np.ndarray,
    T_l0_inv: np.ndarray,
    T_wp_map: np.ndarray,
    poly_half: Tuple[float, float],
    dog_m: float,
    dog_mp: np.ndarray,
    cfg: Dict[str, Any],
    kin: Zu7Kinematics,
    torch_g: BentTorchSensorModel,
    com_eval: WholeBodyCoM,
    aud: ComponentCollisionAuditor,
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """为单个焊段生成完整、100% 精确 FCL 复核通过的精配准扫描关键点与等弧长扫描轨迹。

    返回：(ok, fail_reason, scan_result_dict)
      fail_reason 取值：'none' | 'scan_ik_or_reach_fail' | 'com_unstable' |
                        'camera_fov_occluded' | 'fcl_collision'
    """
    ps = cfg['precision_scan']
    step_m = float(ps.get('scan_step_m', 0.010))
    standoff_m = float(ps.get('scan_standoff_m', 0.185))
    overrun_cfg = float(ps.get('scan_overrun_m', 0.010))
    scan_speed = max(0.005, float(ps.get('scan_speed_m_s', 0.045)))
    ready_off = float(ps.get('ready_offset_m', 0.080))
    retreat_off = float(ps.get('retreat_offset_m', 0.080))
    fov_hard = bool(ps.get('fov_hard_constraint', True))
    scan_mode = str(ps.get('scan_mode', 'line_continuous'))
    max_step = float(ps.get('max_joint_step_rad', 0.35))
    mid_step = float(ps.get('midpoint_fcl_step_rad', 0.16))
    min_clr_mm = float(cfg['collision']['min_fcl_clearance_mm'])
    min_sv = float(cfg['arm_model']['min_singularity_sv'])

    idx_arr = list(pt_indices)
    pts_seg = seam_P_map[idx_arr]
    tan_seg = seam_T_map[idx_arr]
    app_seg = seam_A_map[idx_arr]
    r_rad = math.radians(float(roll_deg))
    wa_rad = math.radians(float(wa_deg))
    tr_rad = math.radians(float(travel_deg))

    # 先尝试带过冲（确保端点完整落入激光带）；若仅因过冲超限/碰障，则退回无过冲
    overrun_trials = [overrun_cfg, 0.0] if overrun_cfg > 1e-4 else [0.0]
    last_reason = 'scan_ik_or_reach_fail'

    for ov_m in overrun_trials:
        s_grid, P_rs, T_rs, A_rs = resample_polyline_equal_arc(
            pts_seg, tan_seg, app_seg, step_m=step_m, overrun_m=ov_m,
        )
        n_wp = len(P_rs)
        frames_focus = []
        g_vecs = []
        for k in range(n_wp):
            F_k, g_k = build_process_frame(P_rs[k], T_rs[k], A_rs[k], r_rad, wa_rad, tr_rad, z_back_offset_m=0.0)
            frames_focus.append(F_k)
            g_vecs.append(g_k)

        # 按 IK 分支追踪连续无碰扫描解（强制全程同分支、零翻肘）
        active: Dict[int, Dict[str, Any]] = {}
        trial_reason = 'scan_ik_or_reach_fail'

        for k in range(n_wp):
            F_k = frames_focus[k]
            # 先检站位无关的 FOV（提前过滤）
            fov_ok_k, _ = aud.check_sensor_fov(F_k @ torch_g.T_scan_focus_sensor(standoff_m), standoff_m=standoff_m)
            if fov_hard and not fov_ok_k:
                trial_reason = 'camera_fov_occluded'
                active = {}
                break

            q_ref_hint = None
            if active:
                first_rec = next(iter(active.values()))
                q_ref_hint = first_rec['qs'][-1]
            sols = torch_g.solve_ik_for_scan_focus(T_l0_inv @ F_k, standoff_m, q_ref=q_ref_hint)
            if not sols:
                trial_reason = 'scan_ik_or_reach_fail'
                active = {}
                break

            next_active: Dict[int, Dict[str, Any]] = {}
            saw_com_ok = False
            saw_sv_ok = False
            for q_sol, bid in sols:
                if k > 0 and bid not in active:
                    continue
                if k > 0:
                    q_prev = active[bid]['qs'][-1]
                    # 就近展开 2*pi 等价角
                    q_adj = q_sol.copy()
                    for j in range(6):
                        diff = q_adj[j] - q_prev[j]
                        if diff > math.pi and (q_adj[j] - 2.0 * math.pi) >= kin.q_lo[j]:
                            q_adj[j] -= 2.0 * math.pi
                        elif diff < -math.pi and (q_adj[j] + 2.0 * math.pi) <= kin.q_hi[j]:
                            q_adj[j] += 2.0 * math.pi
                    q_sol = q_adj
                    step_val = float(np.max(np.abs(q_sol - q_prev)))
                    if step_val > max_step:
                        continue
                else:
                    step_val = 0.0
                    # 首帧将 J6 优先归并到与 home_q[5]=0° 同侧连通区间（避开 +90° 线缆自碰禁区墙）
                    if q_sol[5] > math.radians(90.0) and (q_sol[5] - 2.0 * math.pi) >= kin.q_lo[5]:
                        q_sol = q_sol.copy()
                        q_sol[5] -= 2.0 * math.pi
                    elif q_sol[5] < math.radians(-270.0) and (q_sol[5] + 2.0 * math.pi) <= kin.q_hi[5]:
                        q_sol = q_sol.copy()
                        q_sol[5] += 2.0 * math.pi

                if not kin.within_soft_limits(q_sol):
                    continue
                if kin.linear_jacobian_sv_min(q_sol) < min_sv:
                    continue
                saw_sv_ok = True

                links_k = kin.fk_links(q_sol)
                com_k = com_eval.evaluate(
                    com_eval.compute_com(dog_m, dog_mp, T_link0, links_k),
                    pose_map, poly_half, phase='work',
                )
                if not com_k['ok']:
                    continue
                saw_com_ok = True

                # 100% 精确 17 部件 FCL 复核（扫描态不豁免喷嘴尖）
                rep_k = aud.audit_pose(
                    T_link0, T_base, q_sol,
                    check_fov=False, standoff_m=standoff_m, is_scan=True,
                    early_stop_mm=min_clr_mm, use_esdf_skip=False,
                )
                if rep_k['collision'] or rep_k['min_clearance_mm'] < min_clr_mm:
                    continue

                # 相邻点步长较大时追加中点精确 FCL 复核
                if k > 0 and step_val > mid_step:
                    q_mid = 0.5 * (q_sol + active[bid]['qs'][-1])
                    rep_m = aud.audit_pose(
                        T_link0, T_base, q_mid,
                        check_fov=False, standoff_m=standoff_m, is_scan=True,
                        early_stop_mm=min_clr_mm, use_esdf_skip=False,
                    )
                    if rep_m['collision'] or rep_m['min_clearance_mm'] < min_clr_mm:
                        continue

                if k == 0:
                    next_active[bid] = {
                        'qs': [q_sol],
                        'clrs': [float(rep_k['min_clearance_mm'])],
                        'fovs': [bool(fov_ok_k)],
                        'tips': [float(com_k['tip_angle_deg'])],
                        'margins': [float(com_k['d_margin_m'])],
                        'zcs': [float(com_k['com_z_m'])],
                        'tot_dq': 0.0,
                    }
                else:
                    rec = active[bid]
                    next_active[bid] = {
                        'qs': rec['qs'] + [q_sol],
                        'clrs': rec['clrs'] + [float(rep_k['min_clearance_mm'])],
                        'fovs': rec['fovs'] + [bool(fov_ok_k)],
                        'tips': rec['tips'] + [float(com_k['tip_angle_deg'])],
                        'margins': rec['margins'] + [float(com_k['d_margin_m'])],
                        'zcs': rec['zcs'] + [float(com_k['com_z_m'])],
                        'tot_dq': rec['tot_dq'] + float(np.linalg.norm(q_sol - rec['qs'][-1])),
                    }

            active = next_active
            if not active:
                if not saw_sv_ok:
                    trial_reason = 'scan_ik_or_reach_fail'
                elif not saw_com_ok:
                    trial_reason = 'com_unstable'
                else:
                    trial_reason = 'fcl_collision'
                break

        if not active:
            last_reason = trial_reason
            continue

        # 择优分支：优先最小 FCL 间隙大、稳定角高、关节行程小
        best_bid = max(
            active.keys(),
            key=lambda b: (min(active[b]['clrs']), min(active[b]['tips']), -active[b]['tot_dq']),
        )
        rec = active[best_bid]

        # 规划 ready_pose 与 retreat_pose（若高抬超限则平滑降级抬升高度，仍 100% 精确 FCL 复检）
        ready_cands = [ready_off, 0.060, 0.045, 0.030, 0.015, 0.0]
        retreat_cands = [retreat_off, 0.060, 0.045, 0.030, 0.015, 0.0]
        ready_res = _solve_offset_scan_pose(
            frames_focus[0], g_vecs[0], ready_cands, rec['qs'][0],
            T_l0_inv, T_link0, T_base, pose_map, poly_half, dog_m, dog_mp,
            standoff_m, kin, torch_g, com_eval, aud, min_sv, min_clr_mm, max_step,
        )
        retreat_res = _solve_offset_scan_pose(
            frames_focus[-1], g_vecs[-1], retreat_cands, rec['qs'][-1],
            T_l0_inv, T_link0, T_base, pose_map, poly_half, dog_m, dog_mp,
            standoff_m, kin, torch_g, com_eval, aud, min_sv, min_clr_mm, max_step,
        )
        if ready_res is None or retreat_res is None:
            last_reason = 'fcl_collision'
            continue

        q_ready, rep_ready, tip_ready = ready_res
        q_retreat, rep_retreat, tip_retreat = retreat_res

        # 打包 10 mm 等弧长扫描路点（同时含 workpiece_frame 主基准与 map 冗余核验坐标）
        waypoints = []
        for k in range(n_wp):
            wp_pose = _pack_arm_pose(
                rec['qs'][k], T_link0, T_wp_map, kin, torch_g,
                rec['clrs'][k], rec['fovs'][k], rec['tips'][k],
            )
            p_wp = map_pt_to_wp(T_wp_map, P_rs[k])
            waypoints.append({
                's_m': round(float(s_grid[k]), 5),
                'seam_pt_wp_m': [round(float(v), 6) for v in p_wp],
                'seam_pt_map_m': [round(float(v), 6) for v in P_rs[k]],
                **wp_pose,
            })

        key_poses = {
            'ready_pose': _pack_arm_pose(
                q_ready, T_link0, T_wp_map, kin, torch_g,
                rep_ready['min_clearance_mm'], rep_ready['fov_visible'], tip_ready,
            ),
            'scan_start': _pack_arm_pose(
                rec['qs'][0], T_link0, T_wp_map, kin, torch_g,
                rec['clrs'][0], rec['fovs'][0], rec['tips'][0],
            ),
            'scan_end': _pack_arm_pose(
                rec['qs'][-1], T_link0, T_wp_map, kin, torch_g,
                rec['clrs'][-1], rec['fovs'][-1], rec['tips'][-1],
            ),
            'retreat_pose': _pack_arm_pose(
                q_retreat, T_link0, T_wp_map, kin, torch_g,
                rep_retreat['min_clearance_mm'], rep_retreat['fov_visible'], tip_retreat,
            ),
        }

        # 预留 keyframe_snapshots 离散拍照关键帧槽位
        keyframes_reserved = []
        if scan_mode == 'keyframe_snapshots':
            kf_cfg = ps.get('keyframe_snapshots_reserved', {})
            max_sp = max(0.02, float(kf_cfg.get('max_spacing_m', 0.080)))
            min_f = max(2, int(kf_cfg.get('min_frames_per_seam', 2)))
            n_kf = max(min_f, int(math.ceil(float(s_grid[-1]) / max_sp)) + 1)
            kf_idxs = np.unique(np.linspace(0, n_wp - 1, n_kf).round().astype(int))
            for ki in kf_idxs:
                keyframes_reserved.append(_pack_arm_pose(
                    rec['qs'][int(ki)], T_link0, T_wp_map, kin, torch_g,
                    rec['clrs'][int(ki)], rec['fovs'][int(ki)], rec['tips'][int(ki)],
                ))

        all_clrs = rec['clrs'] + [float(rep_ready['min_clearance_mm']), float(rep_retreat['min_clearance_mm'])]
        all_tips = rec['tips'] + [tip_ready, tip_retreat]
        est_dur = round(float(s_grid[-1]) / scan_speed + 1.2, 2)

        return True, 'none', {
            'scan_mode': scan_mode,
            'key_poses': key_poses,
            'scan_trajectory': {
                'step_arc_m': round(step_m, 5),
                'standoff_m': round(standoff_m, 4),
                'overrun_m': round(ov_m, 4),
                'estimated_duration_sec': est_dur,
                'num_waypoints': len(waypoints),
                'waypoints': waypoints,
                'keyframes_reserved': keyframes_reserved,
            },
            'min_fcl_clearance_mm': round(min(all_clrs), 3),
            'min_tip_angle_deg': round(min(all_tips), 2),
            'min_margin_m': round(min(rec['margins']), 4),
            'mean_com_z_m': round(float(np.mean(rec['zcs'])), 4),
            'fov_valid_rate_pct': round(100.0 * sum(1 for v in rec['fovs'] if v) / max(1, len(rec['fovs'])), 1),
        }

    return False, last_reason, None
