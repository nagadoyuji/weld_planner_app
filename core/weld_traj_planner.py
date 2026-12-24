"""
================================================================================
文件：core/weld_traj_planner.py
用途：阶段三核心规划器——在已选定的机器狗焊接站位上，为每条负责的焊缝/焊段生成
      完整、连续、100% 精确 17 部件 FCL（含外碰 + 内部自碰）与 84.6 kg 重心门禁
      复核通过的机械臂焊接位姿与关节轨迹：
        approach_pose（焊前安全趋近位，全长喷嘴检查）
          -> weld_start -> 等弧长连续焊接路点 weld_trajectory (默认 10 mm) -> weld_end
          -> retract_pose（收弧安全撤回位，全长喷嘴检查）

核心安全保障：
  1. 强制同分支连续解析 IK（零翻肘），首帧 J6 自动归并至 [-270°, +90°] 无线缆自碰墙区间；
  2. 焊接路点全量校验软限位、奇异值 σ_min、84.6 kg 整机 3D 重心稳定（>= 19.0°）、
     17 部件精确 FCL（外碰 + 内部自碰，use_esdf_skip=False）以及相邻步长较大时的中点 FCL；
  3. 焊前趋近位与收弧撤回位按 is_scan=True（喷嘴全长不豁免）做精确 FCL 与中点复检，
     同时导出 workpiece_frame 主基准 TCP 位姿、map 系冗余位姿与 Zu7 关节角 q_rad / q_deg。
================================================================================
"""
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .collision import ComponentCollisionAuditor
from .kinematics_zu7 import Zu7Kinematics
from .q2b_posture import WholeBodyCoM
from .scan_planner import _pack_arm_pose, build_azimuth_process_frame, build_process_frame, resample_polyline_equal_arc
from .torch_sensor import BentTorchSensorModel
from .transforms import T_to_pose6d_dict, map_pt_to_wp


def _solve_offset_weld_pose(
    F_tcp_map: np.ndarray,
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
    kin: Zu7Kinematics,
    torch_g: BentTorchSensorModel,
    com_eval: WholeBodyCoM,
    aud: ComponentCollisionAuditor,
    min_sv: float,
    min_clr_mm: float,
    max_step_rad: float,
) -> Optional[Tuple[np.ndarray, float, float, float, float, float]]:
    """沿进枪反法向（-g_w）抬升求解无外碰/无自碰的焊前趋近位或收弧撤回位，并校验中点安全。"""
    for off_m in offset_candidates_m:
        F_off = F_tcp_map.copy()
        F_off[:3, 3] = F_tcp_map[:3, 3] - g_w * float(off_m)
        sols = torch_g.solve_ik_for_tcp(T_l0_inv @ F_off, q_ref=q_ref)
        if not sols:
            continue
        sols.sort(key=lambda sb: float(np.max(np.abs(sb[0] - q_ref))))
        for q_raw, _ in sols:
            q_c = q_raw.copy()
            for j in range(6):
                diff = q_c[j] - q_ref[j]
                if diff > math.pi and (q_c[j] - 2.0 * math.pi) >= kin.q_lo[j]:
                    q_c[j] -= 2.0 * math.pi
                elif diff < -math.pi and (q_c[j] + 2.0 * math.pi) <= kin.q_hi[j]:
                    q_c[j] += 2.0 * math.pi
            if float(np.max(np.abs(q_c - q_ref))) > max(max_step_rad * 2.4, 1.1):
                continue
            if not kin.within_soft_limits(q_c):
                continue
            sv_c = kin.linear_jacobian_sv_min(q_c)
            if sv_c < min_sv:
                continue
            lim_c = kin.min_limit_margin_deg(q_c)
            links_c = kin.fk_links(q_c)
            com_c = com_eval.evaluate(
                com_eval.compute_com(dog_m, dog_mp, T_link0, links_c),
                pose_map, poly_half, phase='work',
            )
            if not com_c['ok']:
                continue
            # 抬升过渡位优先按 is_scan=True（喷嘴全长防碰）校验；仅在 off_m==0 贴焊退化时放宽为焊接态
            chk_full_noz = (float(off_m) >= 0.014)
            rep_c = aud.audit_pose(
                T_link0, T_base, q_c,
                check_fov=False, is_scan=chk_full_noz,
                early_stop_mm=min_clr_mm, use_esdf_skip=False,
            )
            if rep_c['collision'] or rep_c['min_clearance_mm'] < min_clr_mm:
                continue
            q_mid = 0.5 * (q_c + q_ref)
            rep_mid = aud.audit_pose(
                T_link0, T_base, q_mid,
                check_fov=False, is_scan=False,
                early_stop_mm=min_clr_mm, use_esdf_skip=False,
            )
            if rep_mid['collision'] or rep_mid['min_clearance_mm'] < min_clr_mm:
                continue
            return (
                q_c,
                float(rep_c['min_clearance_mm']),
                float(com_c['tip_angle_deg']),
                float(com_c['d_margin_m']),
                float(lim_c),
                float(sv_c),
            )
    return None


def plan_segment_weld_trajectory(
    seam_P_map: np.ndarray,
    seam_T_map: np.ndarray,
    seam_A_map: np.ndarray,
    pt_indices: Sequence[int],
    roll_deg: float,
    wa_deg: float,
    travel_deg: float,
    stickout_m: float,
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
    orient_mode: str = 'tangent',
    az_map_rad: float = 0.0,
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """为单个焊段生成完整、100% 精确 FCL 复核通过的阶段三机械臂焊接轨迹与进退安全位。

    返回：(ok, fail_reason, weld_result_dict)
      fail_reason 取值：'none' | 'weld_ik_or_reach_fail' | 'com_unstable' | 'fcl_collision'
    """
    proc_def = cfg['welding_process']['defaults']
    weld_step_m = float(proc_def.get('weld_step_m', 0.010))
    weld_speed = max(0.003, float(proc_def.get('weld_speed_m_s', 0.015)))
    approach_off = float(proc_def.get('weld_approach_offset_m', 0.060))
    retract_off = float(proc_def.get('weld_retract_offset_m', 0.060))
    max_step = float(proc_def.get('max_joint_step_rad', 0.45))
    mid_step = float(proc_def.get('midpoint_fcl_step_rad', 0.20))
    min_clr_mm = float(cfg['collision']['min_fcl_clearance_mm'])
    min_sv = float(cfg['arm_model']['min_singularity_sv'])

    idx_arr = list(pt_indices)
    pts_seg = seam_P_map[idx_arr]
    tan_seg = seam_T_map[idx_arr]
    app_seg = seam_A_map[idx_arr]
    r_rad = math.radians(float(roll_deg))
    wa_rad = math.radians(float(wa_deg))
    tr_rad = math.radians(float(travel_deg))

    s_grid, P_rs, T_rs, A_rs = resample_polyline_equal_arc(
        pts_seg, tan_seg, app_seg, step_m=weld_step_m, overrun_m=0.0,
    )
    n_wp = len(P_rs)
    frames_tcp: List[np.ndarray] = []
    g_vecs: List[np.ndarray] = []
    for k in range(n_wp):
        if orient_mode == 'azimuth':
            F_k, g_k = build_azimuth_process_frame(
                P_rs[k], A_rs[k], float(az_map_rad), wa_rad, tr_rad, z_back_offset_m=float(stickout_m),
            )
        else:
            F_k, g_k = build_process_frame(
                P_rs[k], T_rs[k], A_rs[k], r_rad, wa_rad, tr_rad, z_back_offset_m=float(stickout_m),
            )
        frames_tcp.append(F_k)
        g_vecs.append(g_k)

    # 按 IK 分支追踪连续同分支焊接解（强制全程零翻肘、零自碰、零外碰）
    active: Dict[int, Dict[str, Any]] = {}
    fail_reason = 'weld_ik_or_reach_fail'

    for k in range(n_wp):
        F_k = frames_tcp[k]
        q_ref_hint = next(iter(active.values()))['qs'][-1] if active else None
        sols = torch_g.solve_ik_for_tcp(T_l0_inv @ F_k, q_ref=q_ref_hint)
        if not sols:
            fail_reason = 'weld_ik_or_reach_fail'
            active = {}
            break

        next_active: Dict[int, Dict[str, Any]] = {}
        saw_sv_ok = False
        saw_com_ok = False
        for q_sol, bid in sols:
            if k > 0 and bid not in active:
                continue
            if k > 0:
                q_prev = active[bid]['qs'][-1]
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
                # 首帧将 J6 归并到与 home_q[5]=0° 同侧连通区间（避开 +90° 线缆自碰禁区墙）
                if q_sol[5] > math.radians(90.0) and (q_sol[5] - 2.0 * math.pi) >= kin.q_lo[5]:
                    q_sol = q_sol.copy()
                    q_sol[5] -= 2.0 * math.pi
                elif q_sol[5] < math.radians(-270.0) and (q_sol[5] + 2.0 * math.pi) <= kin.q_hi[5]:
                    q_sol = q_sol.copy()
                    q_sol[5] += 2.0 * math.pi

            if not kin.within_soft_limits(q_sol):
                continue
            sv_k = kin.linear_jacobian_sv_min(q_sol)
            if sv_k < min_sv:
                continue
            saw_sv_ok = True
            lim_k = kin.min_limit_margin_deg(q_sol)

            links_k = kin.fk_links(q_sol)
            com_k = com_eval.evaluate(
                com_eval.compute_com(dog_m, dog_mp, T_link0, links_k),
                pose_map, poly_half, phase='work',
            )
            if not com_k['ok']:
                continue
            saw_com_ok = True

            # 100% 精确 17 部件 FCL（含外碰 + 内部自碰，焊接态允许近缝贴焊段豁免）
            rep_k = aud.audit_pose(
                T_link0, T_base, q_sol,
                check_fov=False, is_scan=False,
                early_stop_mm=min_clr_mm, use_esdf_skip=False,
            )
            if rep_k['collision'] or rep_k['min_clearance_mm'] < min_clr_mm:
                continue

            if k > 0 and step_val > mid_step:
                q_mid = 0.5 * (q_sol + active[bid]['qs'][-1])
                rep_m = aud.audit_pose(
                    T_link0, T_base, q_mid,
                    check_fov=False, is_scan=False,
                    early_stop_mm=min_clr_mm, use_esdf_skip=False,
                )
                if rep_m['collision'] or rep_m['min_clearance_mm'] < min_clr_mm:
                    continue

            if k == 0:
                next_active[bid] = {
                    'qs': [q_sol],
                    'clrs': [float(rep_k['min_clearance_mm'])],
                    'tips': [float(com_k['tip_angle_deg'])],
                    'margins': [float(com_k['d_margin_m'])],
                    'zcs': [float(com_k['com_z_m'])],
                    'lims': [float(lim_k)],
                    'svs': [float(sv_k)],
                    'tot_dq': 0.0,
                }
            else:
                rec = active[bid]
                next_active[bid] = {
                    'qs': rec['qs'] + [q_sol],
                    'clrs': rec['clrs'] + [float(rep_k['min_clearance_mm'])],
                    'tips': rec['tips'] + [float(com_k['tip_angle_deg'])],
                    'margins': rec['margins'] + [float(com_k['d_margin_m'])],
                    'zcs': rec['zcs'] + [float(com_k['com_z_m'])],
                    'lims': rec['lims'] + [float(lim_k)],
                    'svs': rec['svs'] + [float(sv_k)],
                    'tot_dq': rec['tot_dq'] + float(np.linalg.norm(q_sol - rec['qs'][-1])),
                }

        active = next_active
        if not active:
            if not saw_sv_ok:
                fail_reason = 'weld_ik_or_reach_fail'
            elif not saw_com_ok:
                fail_reason = 'com_unstable'
            else:
                fail_reason = 'fcl_collision'
            break

    if not active:
        return False, fail_reason, None

    best_bid = max(
        active.keys(),
        key=lambda b: (min(active[b]['clrs']), min(active[b]['tips']), -active[b]['tot_dq']),
    )
    rec = active[best_bid]

    # 求解焊前安全趋近位 approach_pose 与收弧安全撤回位 retract_pose（严禁 0.0 mm 零退刀孤岛死锁，至少保留 >= 15 mm 真实可进出空间）
    app_cands = [approach_off, 0.045, 0.030, 0.020, 0.015]
    ret_cands = [retract_off, 0.045, 0.030, 0.020, 0.015]
    app_res = _solve_offset_weld_pose(
        frames_tcp[0], g_vecs[0], app_cands, rec['qs'][0],
        T_l0_inv, T_link0, T_base, pose_map, poly_half, dog_m, dog_mp,
        kin, torch_g, com_eval, aud, min_sv, min_clr_mm, max_step,
    )
    ret_res = _solve_offset_weld_pose(
        frames_tcp[-1], g_vecs[-1], ret_cands, rec['qs'][-1],
        T_l0_inv, T_link0, T_base, pose_map, poly_half, dog_m, dog_mp,
        kin, torch_g, com_eval, aud, min_sv, min_clr_mm, max_step,
    )
    if app_res is None or ret_res is None:
        return False, 'fcl_collision', None

    q_app, clr_app, tip_app, mgn_app, lim_app, sv_app = app_res
    q_ret, clr_ret, tip_ret, mgn_ret, lim_ret, sv_ret = ret_res

    # 打包等弧长焊接轨迹路点（同时含 workpiece_frame 主基准与 map 冗余核验位姿）
    waypoints: List[Dict[str, Any]] = []
    for k in range(n_wp):
        q_k = rec['qs'][k]
        links_k = kin.fk_links(q_k)
        T_map_tcp = T_link0 @ links_k['Link_6'] @ torch_g.T_6_tcp
        T_wp_tcp = T_wp_map @ T_map_tcp
        p_wp = map_pt_to_wp(T_wp_map, P_rs[k])
        waypoints.append({
            's_m': round(float(s_grid[k]), 5),
            'seam_pt_wp_m': [round(float(v), 6) for v in p_wp],
            'seam_pt_map_m': [round(float(v), 6) for v in P_rs[k]],
            'tcp_pose_wp': T_to_pose6d_dict(T_wp_tcp),
            'tcp_pose_map': T_to_pose6d_dict(T_map_tcp),
            'q_rad': [round(float(v), 6) for v in q_k],
            'q_deg': [round(float(math.degrees(v)), 3) for v in q_k],
            'fcl_clearance_mm': round(float(rec['clrs'][k]), 3),
            'tip_angle_deg': round(float(rec['tips'][k]), 2),
        })

    approach_pose = _pack_arm_pose(q_app, T_link0, T_wp_map, kin, torch_g, clr_app, True, tip_app)
    weld_start = _pack_arm_pose(rec['qs'][0], T_link0, T_wp_map, kin, torch_g, rec['clrs'][0], True, rec['tips'][0])
    weld_end = _pack_arm_pose(rec['qs'][-1], T_link0, T_wp_map, kin, torch_g, rec['clrs'][-1], True, rec['tips'][-1])
    retract_pose = _pack_arm_pose(q_ret, T_link0, T_wp_map, kin, torch_g, clr_ret, True, tip_ret)

    all_clrs = rec['clrs'] + [clr_app, clr_ret]
    all_tips = rec['tips'] + [tip_app, tip_ret]
    all_mgns = rec['margins'] + [mgn_app, mgn_ret]
    all_lims = rec['lims'] + [lim_app, lim_ret]
    all_svs = rec['svs'] + [sv_app, sv_ret]
    est_dur = round(float(s_grid[-1]) / weld_speed + 1.0, 2)

    return True, 'none', {
        'approach_pose': approach_pose,
        'weld_start': weld_start,
        'weld_end': weld_end,
        'retract_pose': retract_pose,
        'weld_trajectory': {
            'step_arc_m': round(weld_step_m, 5),
            'weld_speed_m_s': round(weld_speed, 4),
            'estimated_duration_sec': est_dur,
            'num_waypoints': len(waypoints),
            'waypoints': waypoints,
        },
        'min_fcl_clearance_mm': round(min(all_clrs), 3),
        'min_tip_angle_deg': round(min(all_tips), 2),
        'min_margin_m': round(min(all_mgns), 4),
        'min_limit_margin_deg': round(min(all_lims), 2),
        'min_singularity_sv': round(min(all_svs), 4),
        'mean_com_z_m': round(float(np.mean(rec['zcs'])), 4),
        'wire_stickout_m': round(float(stickout_m), 4),
        'work_angle_deg': round(float(wa_deg), 2),
        'travel_angle_deg': round(float(travel_deg), 2),
        'roll_deg': round(float(roll_deg), 2),
    }
