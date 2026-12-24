"""
================================================================================
文件：core/station_transit_planner.py
用途：站内机械臂空程过渡轨迹规划器与多轴防甩动引擎：
  1. 动态计算机械臂「外侧优先」移动方向 u_outer_dog：
     - 若机械臂偏心安装在狗背某侧（如偏前/偏后/偏左/偏右），优先靠近机器狗外缘侧；
     - 若机械臂居中安装在狗背正中，优先靠近远离工件的开放外侧；
     - 在规划过渡中转姿态与 J1 旋转方向时优先让大臂/肘部沿外侧移动，避免贴近工件或横扫机身；
  2. 多轴连续解缠（J1 / J5 / J6）：
     - 在 JAKA Zu7 软限位与 J6 无线缆自碰墙区间 [-270°, +90°] 内，将整段焊缝任务的
       全部关节角同步按 2π 周期就近对齐到前驱姿态（采集末点 CAPn 或上一焊缝撤回位），
       彻底消除采集结束转入焊接或焊缝切换时的 360° 大幅度甩臂；
  3. 100% 精确验证的空程过渡轨迹规划（plan_safe_arm_transit）：
     - 逐小步严格校验：关节软限位 + 17 部件精确 FCL（外碰 + 内部自碰 + 禁钻工件下方）
       + 84.6 kg 整机 3D 重心稳定（抗倾覆稳定角与支撑裕度均满足 work 门禁）；
     - 分层搜索策略：直线无碰 -> 外侧紧凑收肘中转（单中转 / 收肘-外侧转腰-展臂）
       -> 安全收臂位 home_q 中转 -> 确定性 6-DoF RRT-Connect + 捷径平滑；
  4. 为每个焊接站位的全部焊缝补齐 `transit_from_prev` 及站末 `return_home_transit`，
     并同步刷新站级最小 FCL 间隙与整机重心稳定指标。
================================================================================
"""
import hashlib
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .collision import ComponentCollisionAuditor
from .kinematics_zu7 import Zu7Kinematics
from .nav2d import outward_dir
from .q2b_posture import WholeBodyCoM, make_station_transforms
from .torch_sensor import BentTorchSensorModel
from .transforms import inv_T, rot_to_rpy, wrap_pi


# J6 线缆自碰禁区墙相位（+90° + k*360° 处焊枪后置线缆易与 Link_4/5 发生缠绕干涉）
_J6_WALL_RAD = math.radians(90.0)


def _j6_crosses_cable_wall(q6_a: float, q6_b: float) -> bool:
    """判断 J6 从 q6_a 直线运动到 q6_b 是否跨越 +90° (mod 360°) 线缆自碰禁区墙。"""
    lo_v = min(float(q6_a), float(q6_b))
    hi_v = max(float(q6_a), float(q6_b))
    for wk in (-2, -1, 0, 1, 2):
        wall = _J6_WALL_RAD + wk * 2.0 * math.pi
        if lo_v < wall < hi_v:
            return True
    return False


def compute_outer_side_dir_dog(
    pose_map: Sequence[float],
    wp_obb: Sequence[float],
    arm_mount_xyz: Sequence[float],
) -> np.ndarray:
    """计算机器狗机身坐标系下的「外侧优先」单位二维方向向量 u_outer_dog = [ux, uy]。

    物理含义（适配任意机械臂安装位置）：
      - u_away_dog：从工件指向机器狗外侧开放空间的单位方向（避开工件拥挤侧）；
      - u_mount_dog：若机械臂偏心安装在狗背某侧（sqrt(ax^2 + ay^2) > 3 cm），由狗中心指向
        机械臂基座安装侧外缘的单位方向；
      - 融合规则：
        * 居中安装：直接采用 u_away_dog（远离工件的开放外侧）；
        * 偏心安装：若安装外缘与远离工件方向夹角未完全反向，则加权融合（0.65 安装外缘 + 0.35 开放外侧）；
          若两者近乎反向（安装侧紧贴工件），优先取远离工件的外侧开放半空间并叠加垂直于连线的切向分量，
          既不朝工件侧伸臂碰撞，也避免在狗背上反向横甩。
    """
    dog_yaw = float(pose_map[2])
    out_map = outward_dir(pose_map, [wp_obb])
    c_y, s_y = math.cos(dog_yaw), math.sin(dog_yaw)
    # 旋转至机器狗局部系：R_z(-dog_yaw) @ out_map
    u_away = np.array([
        c_y * float(out_map[0]) + s_y * float(out_map[1]),
        -s_y * float(out_map[0]) + c_y * float(out_map[1]),
    ], dtype=np.float64)
    n_aw = float(np.linalg.norm(u_away))
    if n_aw > 1e-9:
        u_away /= n_aw
    else:
        u_away = np.array([0.0, 1.0], dtype=np.float64)

    ax, ay = float(arm_mount_xyz[0]), float(arm_mount_xyz[1])
    r_m = math.hypot(ax, ay)
    if r_m <= 0.03:
        return u_away

    u_mount = np.array([ax / r_m, ay / r_m], dtype=np.float64)
    dot_val = float(np.dot(u_mount, u_away))
    if dot_val >= -0.35:
        v = 0.65 * u_mount + 0.35 * u_away
    else:
        # 偏心安装侧正对工件时，偏向远离工件侧并略偏向安装外侧法向，避免钻向工件
        v = 0.30 * u_mount + 0.70 * u_away
    nv = float(np.linalg.norm(v))
    return (v / nv) if nv > 1e-9 else u_away


def _arm_outer_alignment_score(
    q: np.ndarray,
    T_base_inv: np.ndarray,
    T_link0: np.ndarray,
    arm_mount_xy: np.ndarray,
    u_outer_dog: np.ndarray,
    kin: Zu7Kinematics,
) -> float:
    """评估单帧关节角 q 下机械臂肘部（Link_3）与腕部（Link_5）在机器狗外侧方向的投影得分。

    返回标量（m）：正值表示大臂/肘部位于更靠近外侧的开放空间，负值表示偏向内侧/工件侧。
    """
    links = kin.fk_links(q)
    T_b_l0 = T_base_inv @ T_link0
    p3_dog = (T_b_l0 @ links['Link_3'])[:2, 3] - arm_mount_xy
    p5_dog = (T_b_l0 @ links['Link_5'])[:2, 3] - arm_mount_xy
    return float(0.65 * np.dot(p3_dog, u_outer_dog) + 0.35 * np.dot(p5_dog, u_outer_dog))


def find_outer_side_j1_rad(
    u_outer_dog: np.ndarray,
    T_base_inv: np.ndarray,
    T_link0: np.ndarray,
    arm_mount_xy: np.ndarray,
    kin: Zu7Kinematics,
    q_ref_j1: float,
    tuck_tail: Sequence[float] = (math.radians(120.0), math.radians(-124.0), math.radians(94.0), math.radians(90.0), 0.0),
) -> float:
    """自动搜寻使紧凑收肘机械臂最贴近外侧方向 u_outer_dog 的 J1 方位角（与 arm_mount_rpy 无关）。"""
    best_j1 = float(q_ref_j1)
    best_sc = -1e9
    for deg in range(-180, 180, 15):
        j1_raw = math.radians(float(deg))
        # 对齐到距离 q_ref_j1 最近的合法周期
        cands = [j1_raw + k * 2.0 * math.pi for k in (-2, -1, 0, 1, 2)]
        cands = [v for v in cands if kin.q_lo[0] + 0.02 <= v <= kin.q_hi[0] - 0.02]
        if not cands:
            continue
        j1 = min(cands, key=lambda v: abs(v - float(q_ref_j1)))
        q_try = np.array([j1, tuck_tail[0], tuck_tail[1], tuck_tail[2], tuck_tail[3], tuck_tail[4]], dtype=np.float64)
        sc = _arm_outer_alignment_score(q_try, T_base_inv, T_link0, arm_mount_xy, u_outer_dog, kin)
        if sc > best_sc:
            best_sc = sc
            best_j1 = j1
    return best_j1


def unwrap_joint_vec_to_ref(
    q_ref: Sequence[float],
    q_tgt: Sequence[float],
    kin: Zu7Kinematics,
    prefer_outer_j1_rad: Optional[float] = None,
) -> np.ndarray:
    """将目标关节角 q_tgt 按 2π 周期就近对齐到参考角 q_ref（零 FK 变化，防 360° 甩臂）。

    规则：
      - J6 严禁跨越 +90° (mod 360°) 线缆自碰禁区墙；
      - J1 若两个等价周期几乎同样接近（接近 180° 半圈翻转，差值 < 0.45 rad），
        优先选择旋转中点更靠近 prefer_outer_j1_rad（外侧）的方向；
      - 所有轴均严格约束在软限位 [kin.q_lo, kin.q_hi] 内。
    """
    q_r = np.asarray(q_ref, dtype=np.float64)
    q = np.asarray(q_tgt, dtype=np.float64).copy()
    for j in range(6):
        cands = [q[j] + k * 2.0 * math.pi for k in (-2, -1, 0, 1, 2)]
        cands = [v for v in cands if kin.q_lo[j] - 1e-6 <= v <= kin.q_hi[j] + 1e-6]
        if not cands:
            continue
        if j == 5:
            safe_c = [v for v in cands if not _j6_crosses_cable_wall(q_r[5], v)]
            pool = safe_c if safe_c else cands
            q[5] = min(pool, key=lambda v: abs(v - float(q_r[5])))
        elif j == 0 and prefer_outer_j1_rad is not None and len(cands) >= 2:
            cands.sort(key=lambda v: abs(v - float(q_r[0])))
            d0 = abs(cands[0] - float(q_r[0]))
            d1 = abs(cands[1] - float(q_r[0]))
            if abs(d1 - d0) <= 0.45:
                # 接近 180° 平手时，优先沿靠近外侧方位角的半圆旋转
                mid0 = 0.5 * (float(q_r[0]) + cands[0])
                mid1 = 0.5 * (float(q_r[0]) + cands[1])
                e0 = abs(wrap_pi(mid0 - float(prefer_outer_j1_rad)))
                e1 = abs(wrap_pi(mid1 - float(prefer_outer_j1_rad)))
                q[0] = cands[0] if e0 <= e1 else cands[1]
            else:
                q[0] = cands[0]
        else:
            q[j] = min(cands, key=lambda v: abs(v - float(q_r[j])))
    return q


def unwrap_weld_task_joints_to_ref(
    weld_task: Dict[str, Any],
    q_ref: Sequence[float],
    kin: Zu7Kinematics,
    prefer_outer_j1_rad: Optional[float] = None,
) -> None:
    """将整条焊缝任务的全部关节角同步按 2π 周期平移对齐到前驱姿态 q_ref（就地修改）。

    特点：
      - 对 approach_pose / weld_start / weld_trajectory.waypoints / weld_end / retract_pose
        施加完全相同的整圈常数偏移 delta_j = k * 2π（仅对可旋转整圈轴 J1、J5 及必要时的 J6），
        因此每帧 FK 位姿、FCL 间隙与整机 3D 重心 100% 数学不变；
      - 严格校验平移后全段所有路点均落于软限位内，且 J6 永不跨越 +90° 线缆自碰禁区墙；
      - 同步刷新所有路点的 q_rad、q_deg 与 min_limit_margin_deg，消除 CAPn -> WELD1 或
        WELD_i -> WELD_{i+1} 的 360° 无谓转圈。
    """
    pose_refs: List[Dict[str, Any]] = []
    for key in ('approach_pose', 'weld_start', 'weld_end', 'retract_pose'):
        p = weld_task.get(key)
        if isinstance(p, dict) and 'q_rad' in p:
            pose_refs.append(p)
    wt_traj = weld_task.get('weld_trajectory') or {}
    for wp in wt_traj.get('waypoints', []):
        if isinstance(wp, dict) and 'q_rad' in wp:
            pose_refs.append(wp)
    if not pose_refs:
        return

    q_mat = np.asarray([p['q_rad'] for p in pose_refs], dtype=np.float64)  # (M, 6)
    q_app = np.asarray(weld_task['approach_pose']['q_rad'], dtype=np.float64)
    q_r = np.asarray(q_ref, dtype=np.float64)

    shifts = np.zeros(6, dtype=np.float64)
    for j in (0, 4, 5):
        j_min = float(np.min(q_mat[:, j]))
        j_max = float(np.max(q_mat[:, j]))
        valid_ks: List[int] = []
        for k in (-2, -1, 0, 1, 2):
            delta = k * 2.0 * math.pi
            if (j_min + delta) >= kin.q_lo[j] - 1e-6 and (j_max + delta) <= kin.q_hi[j] + 1e-6:
                if j == 5:
                    # J6 严禁跨越 +90° 线缆自碰禁区墙
                    if _j6_crosses_cable_wall(q_r[5], float(q_app[5]) + delta):
                        continue
                valid_ks.append(k)
        if not valid_ks:
            continue

        if j == 0 and prefer_outer_j1_rad is not None and len(valid_ks) >= 2:
            valid_ks.sort(key=lambda k: abs((float(q_app[0]) + k * 2.0 * math.pi) - float(q_r[0])))
            v0 = float(q_app[0]) + valid_ks[0] * 2.0 * math.pi
            v1 = float(q_app[0]) + valid_ks[1] * 2.0 * math.pi
            if abs(abs(v1 - float(q_r[0])) - abs(v0 - float(q_r[0]))) <= 0.45:
                e0 = abs(wrap_pi(0.5 * (float(q_r[0]) + v0) - float(prefer_outer_j1_rad)))
                e1 = abs(wrap_pi(0.5 * (float(q_r[0]) + v1) - float(prefer_outer_j1_rad)))
                best_k = valid_ks[0] if e0 <= e1 else valid_ks[1]
            else:
                best_k = valid_ks[0]
        else:
            best_k = min(valid_ks, key=lambda k: abs((float(q_app[j]) + k * 2.0 * math.pi) - float(q_r[j])))
        shifts[j] = best_k * 2.0 * math.pi

    if float(np.max(np.abs(shifts))) < 1e-6:
        return

    min_lim_deg = 999.0
    for p in pose_refs:
        q_new = np.asarray(p['q_rad'], dtype=np.float64) + shifts
        p['q_rad'] = [round(float(v), 6) for v in q_new]
        if 'q_deg' in p:
            p['q_deg'] = [round(float(math.degrees(v)), 3) for v in q_new]
        min_lim_deg = min(min_lim_deg, float(kin.min_limit_margin_deg(q_new)))
    if 'min_limit_margin_deg' in weld_task:
        weld_task['min_limit_margin_deg'] = round(min(float(weld_task['min_limit_margin_deg']), min_lim_deg), 2)


def _segment_safe_with_com(
    q_a: np.ndarray,
    q_b: np.ndarray,
    T_link0: np.ndarray,
    T_base: np.ndarray,
    T_base_inv: np.ndarray,
    pose_map: Sequence[float],
    poly_half: Tuple[float, float],
    dog_m: float,
    dog_mp: np.ndarray,
    arm_mount_xy: np.ndarray,
    u_outer_dog: np.ndarray,
    kin: Zu7Kinematics,
    com_eval: WholeBodyCoM,
    aud: ComponentCollisionAuditor,
    min_clr_mm: float,
    step_rad: float = 0.09,
    check_start: bool = False,
    start_full_noz: bool = True,
    end_full_noz: bool = True,
    exact_fcl: bool = True,
) -> Tuple[bool, float, float, float, float]:
    """逐密步校验关节直线段 q_a -> q_b 的软限位、17 部件 FCL（含禁钻工件下方）与 3D 重心稳定。

    exact_fcl=False 时启用 ESDF 加速（仍 100% 精确检测内部自碰、狗身碰与禁钻工件下方），用于候选快速筛选；
    最终胜出轨迹必须以 exact_fcl=True（use_esdf_skip=False）100% 精确复检。
    返回：(ok, min_clr_mm, min_tip_angle_deg, min_margin_m, mean_outer_score)
    """
    if _j6_crosses_cable_wall(float(q_a[5]), float(q_b[5])):
        return False, -1.0, 0.0, -1.0, -9.0

    max_d = float(np.max(np.abs(q_b - q_a)))
    n_steps = max(2, int(math.ceil(max_d / step_rad)))
    k_start = 0 if check_start else 1

    min_clr = 1e9
    min_tip = 90.0
    min_mgn = 1e9
    outer_acc = 0.0
    outer_cnt = 0
    T_b_l0 = T_base_inv @ T_link0

    for k in range(k_start, n_steps + 1):
        t = k / float(n_steps)
        q = (1.0 - t) * q_a + t * q_b
        if not kin.within_soft_limits(q):
            return False, -1.0, 0.0, -1.0, -9.0
        links = kin.fk_links(q)
        if not exact_fcl and not aud.fast_esdf_prefilter(T_link0, T_base_inv, links):
            return False, -1.0, 0.0, -1.0, -9.0
        com_r = com_eval.evaluate(
            com_eval.compute_com(dog_m, dog_mp, T_link0, links),
            pose_map, poly_half, phase='work',
        )
        if not com_r['ok']:
            return False, -1.0, float(com_r['tip_angle_deg']), float(com_r['d_margin_m']), -9.0
        # 空程中段一律按 is_scan=True（全长喷嘴防碰 + 自碰 + 禁钻工件下方）；仅在贴焊退化端点处尊重原端点豁免
        use_full_noz = True
        if k == 0 and not start_full_noz:
            use_full_noz = False
        elif k == n_steps and not end_full_noz:
            use_full_noz = False
        rep = aud.audit_pose(
            T_link0, T_base, q,
            check_fov=False, is_scan=use_full_noz,
            early_stop_mm=min_clr_mm, use_esdf_skip=(not exact_fcl),
        )
        if rep['collision'] or rep['min_clearance_mm'] < min_clr_mm:
            return False, float(rep['min_clearance_mm']), float(com_r['tip_angle_deg']), float(com_r['d_margin_m']), -9.0

        min_clr = min(min_clr, float(rep['min_clearance_mm']))
        min_tip = min(min_tip, float(com_r['tip_angle_deg']))
        min_mgn = min(min_mgn, float(com_r['d_margin_m']))

        # 记录大臂肘部/腕部在外侧开放方向的投影（供多候选中优先选外侧路径）
        p3_dog = (T_b_l0 @ links['Link_3'])[:2, 3] - arm_mount_xy
        p5_dog = (T_b_l0 @ links['Link_5'])[:2, 3] - arm_mount_xy
        outer_acc += float(0.65 * np.dot(p3_dog, u_outer_dog) + 0.35 * np.dot(p5_dog, u_outer_dog))
        outer_cnt += 1

    mean_outer = outer_acc / max(1, outer_cnt)
    return True, min_clr, min_tip, min_mgn, mean_outer


def _polyline_safe_with_com(
    knots: Sequence[np.ndarray],
    T_link0: np.ndarray,
    T_base: np.ndarray,
    T_base_inv: np.ndarray,
    pose_map: Sequence[float],
    poly_half: Tuple[float, float],
    dog_m: float,
    dog_mp: np.ndarray,
    arm_mount_xy: np.ndarray,
    u_outer_dog: np.ndarray,
    kin: Zu7Kinematics,
    com_eval: WholeBodyCoM,
    aud: ComponentCollisionAuditor,
    min_clr_mm: float,
    step_rad: float = 0.09,
    start_full_noz: bool = True,
    end_full_noz: bool = True,
    exact_fcl: bool = True,
) -> Tuple[bool, float, float, float, float, float]:
    """整条关节折线安全校验，返回 (ok, min_clr, min_tip, min_mgn, mean_outer, total_dq)。"""
    min_clr = 1e9
    min_tip = 90.0
    min_mgn = 1e9
    outer_w_sum = 0.0
    tot_dq = 0.0
    n_seg = len(knots) - 1
    for k in range(n_seg):
        qa = np.asarray(knots[k], dtype=np.float64)
        qb = np.asarray(knots[k + 1], dtype=np.float64)
        dq = float(np.linalg.norm(qb - qa))
        if dq < 1e-6:
            continue
        ok, c_k, t_k, m_k, o_k = _segment_safe_with_com(
            qa, qb, T_link0, T_base, T_base_inv, pose_map, poly_half,
            dog_m, dog_mp, arm_mount_xy, u_outer_dog, kin, com_eval, aud,
            min_clr_mm, step_rad=step_rad, check_start=(k == 0),
            start_full_noz=(start_full_noz if k == 0 else True),
            end_full_noz=(end_full_noz if k == n_seg - 1 else True),
            exact_fcl=exact_fcl,
        )
        if not ok:
            return False, c_k, t_k, m_k, -9.0, 1e9
        min_clr = min(min_clr, c_k)
        min_tip = min(min_tip, t_k)
        min_mgn = min(min_mgn, m_k)
        outer_w_sum += o_k * dq
        tot_dq += dq
    if tot_dq < 1e-6:
        # 起止点重合，校验单点安全指标
        q0 = np.asarray(knots[0], dtype=np.float64)
        links = kin.fk_links(q0)
        com_r = com_eval.evaluate(com_eval.compute_com(dog_m, dog_mp, T_link0, links), pose_map, poly_half, phase='work')
        rep = aud.audit_pose(
            T_link0, T_base, q0, check_fov=False,
            is_scan=(start_full_noz and end_full_noz),
            early_stop_mm=min_clr_mm, use_esdf_skip=(not exact_fcl),
        )
        ok0 = bool(com_r['ok'] and (not rep['collision']) and rep['min_clearance_mm'] >= min_clr_mm)
        return ok0, float(rep['min_clearance_mm']), float(com_r['tip_angle_deg']), float(com_r['d_margin_m']), 0.0, 0.0
    return True, min_clr, min_tip, min_mgn, (outer_w_sum / tot_dq), tot_dq


def _densify_transit_knots(knots: Sequence[np.ndarray], max_step_rad: float = 0.14) -> List[np.ndarray]:
    """将关节折线按 max_step_rad 均匀加密，保证相邻路点变化平缓且动画插值完全落在安全走廊内。"""
    if not knots:
        return []
    out: List[np.ndarray] = [np.asarray(knots[0], dtype=np.float64).copy()]
    for k in range(len(knots) - 1):
        qa = np.asarray(knots[k], dtype=np.float64)
        qb = np.asarray(knots[k + 1], dtype=np.float64)
        max_d = float(np.max(np.abs(qb - qa)))
        if max_d < 1e-4:
            continue
        n_sub = max(1, int(math.ceil(max_d / max_step_rad)))
        for s in range(1, n_sub + 1):
            t = s / float(n_sub)
            out.append(((1.0 - t) * qa + t * qb).copy())
    # 确保至少保留起止 2 个路点
    if len(out) == 1:
        out.append(np.asarray(knots[-1], dtype=np.float64).copy())
    return out


def _waypoints_to_tcp_wp_xyz_rpy(
    qs: Sequence[np.ndarray],
    T_link0: np.ndarray,
    T_wp_map: np.ndarray,
    kin: Zu7Kinematics,
    torch_g: BentTorchSensorModel,
) -> List[List[float]]:
    """计算过渡轨迹全部路点在工件坐标系下的焊枪 TCP 6D 位姿 [x, y, z, rx, ry, rz] (m, rad)。"""
    res: List[List[float]] = []
    for q in qs:
        links = kin.fk_links(q)
        T_wp_tcp = T_wp_map @ T_link0 @ links['Link_6'] @ torch_g.T_6_tcp
        rpy = rot_to_rpy(T_wp_tcp[:3, :3])
        res.append([
            round(float(T_wp_tcp[0, 3]), 5),
            round(float(T_wp_tcp[1, 3]), 5),
            round(float(T_wp_tcp[2, 3]), 5),
            round(float(rpy[0]), 5),
            round(float(rpy[1]), 5),
            round(float(rpy[2]), 5),
        ])
    return res


def _find_cartesian_escape_chain(
    q_end: np.ndarray,
    u_outer_map: np.ndarray,
    T_link0: np.ndarray,
    T_l0_inv: np.ndarray,
    T_base: np.ndarray,
    pose_map: Sequence[float],
    poly_half: Tuple[float, float],
    dog_m: float,
    dog_mp: np.ndarray,
    kin: Zu7Kinematics,
    torch_g: BentTorchSensorModel,
    com_eval: WholeBodyCoM,
    aud: ComponentCollisionAuditor,
    min_clr_mm: float,
    allow_first_weld_mode: bool = False,
) -> List[np.ndarray]:
    """沿笛卡尔空间「上抬 (+Z) / 外撤 (u_outer_map) / 沿枪后退 (-g)」连续 1~2 步将焊枪与相机
    平滑拉离窄肋槽与狗背近距区，进入高空开阔自由空间（返回不含 q_end 的脱廊路点链）。
    """
    z_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    u_out3 = np.array([float(u_outer_map[0]), float(u_outer_map[1]), 0.0], dtype=np.float64)
    n_o = float(np.linalg.norm(u_out3))
    if n_o > 1e-9:
        u_out3 /= n_o
    else:
        u_out3 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    u_up_out = (0.72 * z_up + 0.69 * u_out3)
    u_up_out /= float(np.linalg.norm(u_up_out))
    u_up_in = (0.85 * z_up - 0.52 * u_out3)
    u_up_in /= float(np.linalg.norm(u_up_in))

    chain: List[np.ndarray] = []
    q_cur = q_end.copy()
    for step_idx in range(2):
        lk0 = kin.fk_links(q_cur)
        T_tcp0 = T_link0 @ lk0['Link_6'] @ torch_g.T_6_tcp
        g_back = -T_tcp0[:3, 2]
        g_back_up = g_back + 0.5 * z_up
        n_gb = float(np.linalg.norm(g_back_up))
        if n_gb > 1e-9:
            g_back_up /= n_gb
        dirs = [z_up, u_up_out, u_out3, g_back, g_back_up, u_up_in]
        dists = (0.045, 0.085, 0.130) if step_idx == 0 else (0.090, 0.140, 0.190)

        best_step = None  # (score, q_next, clr_mm)
        for d_vec in dirs:
            for d_m in dists:
                T_tgt = T_tcp0.copy()
                T_tgt[:3, 3] = T_tcp0[:3, 3] + d_m * d_vec
                sols = torch_g.solve_ik_for_tcp(T_l0_inv @ T_tgt, q_ref=q_cur)
                if not sols:
                    continue
                sols.sort(key=lambda sb: float(np.max(np.abs(sb[0] - q_cur))))
                for q_raw, _ in sols[:3]:
                    q_c = unwrap_joint_vec_to_ref(q_cur, q_raw, kin)
                    if float(np.max(np.abs(q_c - q_cur))) > 0.70:
                        continue
                    if not kin.within_soft_limits(q_c):
                        continue
                    if _j6_crosses_cable_wall(float(q_cur[5]), float(q_c[5])):
                        continue
                    lk = kin.fk_links(q_c)
                    com_c = com_eval.evaluate(com_eval.compute_com(dog_m, dog_mp, T_link0, lk), pose_map, poly_half, phase='work')
                    if not com_c['ok']:
                        continue
                    rep_c = aud.audit_pose(T_link0, T_base, q_c, check_fov=False, is_scan=True, early_stop_mm=min_clr_mm, use_esdf_skip=False)
                    if rep_c['collision'] or rep_c['min_clearance_mm'] < min_clr_mm:
                        continue
                    # 校验微小脱廊段全程安全（仅当起点是退化贴焊端点且为首步时，中段允许焊接态放行）
                    use_scan_mid = not (allow_first_weld_mode and step_idx == 0)
                    seg_ok = True
                    for s_k in (0.25, 0.50, 0.75):
                        qm = (1.0 - s_k) * q_cur + s_k * q_c
                        if not kin.within_soft_limits(qm):
                            seg_ok = False
                            break
                        lkm = kin.fk_links(qm)
                        if not com_eval.evaluate(com_eval.compute_com(dog_m, dog_mp, T_link0, lkm), pose_map, poly_half, phase='work')['ok']:
                            seg_ok = False
                            break
                        repm = aud.audit_pose(T_link0, T_base, qm, check_fov=False, is_scan=use_scan_mid, early_stop_mm=min_clr_mm, use_esdf_skip=False)
                        if repm['collision'] or repm['min_clearance_mm'] < min_clr_mm:
                            seg_ok = False
                            break
                    if not seg_ok:
                        continue
                    clr_c = float(rep_c['min_clearance_mm'])
                    dz_gain = float(T_tgt[2, 3] - T_tcp0[2, 3])
                    out_gain = float(np.dot(T_tgt[:3, 3] - T_tcp0[:3, 3], u_out3))
                    sc = min(clr_c, 20.0) + 25.0 * dz_gain + 15.0 * out_gain
                    if best_step is None or sc > best_step[0]:
                        best_step = (sc, q_c, clr_c)
                    break
        if best_step is None:
            break
        _, q_next, clr_next = best_step
        chain.append(q_next)
        q_cur = q_next
        # 若已明显拉开至开阔安全区（间隙 >= 10.5 mm 且抬升足够），提前结束脱廊
        if clr_next >= 10.5 and step_idx == 0 and float(np.linalg.norm(q_next - q_end)) >= 0.15:
            # 尽量再补一步大抬升确保远离工件顶部轮廓
            continue
    return chain


def plan_safe_arm_transit(
    q_start: Sequence[float],
    q_goal_raw: Sequence[float],
    q_home: Sequence[float],
    from_label: str,
    to_label: str,
    pose_map: Sequence[float],
    T_base: np.ndarray,
    T_link0: np.ndarray,
    T_wp_map: np.ndarray,
    poly_half: Tuple[float, float],
    dog_m: float,
    dog_mp: np.ndarray,
    u_outer_dog: np.ndarray,
    cfg: Dict[str, Any],
    kin: Zu7Kinematics,
    torch_g: BentTorchSensorModel,
    com_eval: WholeBodyCoM,
    aud: ComponentCollisionAuditor,
    exact_goal: bool = False,
) -> Dict[str, Any]:
    """规划站内任意两姿态间 100% 无碰撞、零失稳、外侧优先的机械臂空程过渡轨迹。

    搜索优先级（兼顾最短运动、外侧避让与 100% 重心稳定）：
      1. direct：直接线性关节插值（若起止本身安全且 J1 旋转不大，最快无冗余动作）；
      2. outer_tuck / tuck_turn_untuck：紧凑收肘外侧中转（高稳抗倾覆，沿外侧开放空间转腰）；
      3. home_hub：经安全折叠位 home_q 过渡；
      4. rrt_connect：确定性 6-DoF RRT-Connect（全过程校验 FCL + 3D 重心稳定）+ 捷径平滑。
    """
    min_clr_mm = float(cfg['collision']['min_fcl_clearance_mm'])
    arm_mount_xy = np.asarray(cfg['robot']['dog_to_arm_xyz_m'][:2], dtype=np.float64)
    T_base_inv = inv_T(T_base)

    qa = np.asarray(q_start, dtype=np.float64).copy()
    qh = np.asarray(q_home, dtype=np.float64).copy()
    j1_outer = find_outer_side_j1_rad(u_outer_dog, T_base_inv, T_link0, arm_mount_xy, kin, float(qa[0]))

    if exact_goal:
        qb = np.asarray(q_goal_raw, dtype=np.float64).copy()
    else:
        qb = unwrap_joint_vec_to_ref(qa, q_goal_raw, kin, prefer_outer_j1_rad=j1_outer)

    # 检测起止端点本身是否满足全长喷嘴检查（同时预计算 map 系外侧方向供笛卡尔脱廊使用）
    T_l0_inv = inv_T(T_link0)
    dog_yaw = float(pose_map[2])
    c_dy, s_dy = math.cos(dog_yaw), math.sin(dog_yaw)
    u_outer_map = np.array([
        c_dy * float(u_outer_dog[0]) - s_dy * float(u_outer_dog[1]),
        s_dy * float(u_outer_dog[0]) + c_dy * float(u_outer_dog[1]),
    ], dtype=np.float64)

    rep_qa = aud.audit_pose(T_link0, T_base, qa, check_fov=False, is_scan=True, early_stop_mm=min_clr_mm, use_esdf_skip=False)
    rep_qb = aud.audit_pose(T_link0, T_base, qb, check_fov=False, is_scan=True, early_stop_mm=min_clr_mm, use_esdf_skip=False)
    qa_full_noz = bool((not rep_qa['collision']) and rep_qa['min_clearance_mm'] >= min_clr_mm)
    qb_full_noz = bool((not rep_qb['collision']) and rep_qb['min_clearance_mm'] >= min_clr_mm)

    qa_orig = qa.copy()
    qb_orig = qb.copy()
    peel_prefix: List[np.ndarray] = []
    peel_suffix: List[np.ndarray] = []
    peel_clr = 1e9
    peel_tip = 90.0
    peel_mgn = 1e9

    def _audit_escape_chain(q0: np.ndarray, chain: Sequence[np.ndarray], allow_first_weld: bool) -> Tuple[float, float, float]:
        c_min, t_min, m_min = 1e9, 90.0, 1e9
        pts = [q0] + list(chain)
        for si in range(len(pts) - 1):
            p_a, p_b = pts[si], pts[si + 1]
            use_scan = not (allow_first_weld and si == 0)
            for s_k in (0.0, 0.33, 0.67, 1.0):
                qm = (1.0 - s_k) * p_a + s_k * p_b
                cm = com_eval.evaluate(com_eval.compute_com(dog_m, dog_mp, T_link0, kin.fk_links(qm)), pose_map, poly_half, phase='work')
                rm = aud.audit_pose(T_link0, T_base, qm, check_fov=False, is_scan=(True if (si == 0 and s_k == 1.0) else use_scan), early_stop_mm=min_clr_mm, use_esdf_skip=False)
                c_min = min(c_min, float(rm['min_clearance_mm']))
                t_min = min(t_min, float(cm['tip_angle_deg']))
                m_min = min(m_min, float(cm['d_margin_m']))
        return c_min, t_min, m_min

    # 若起止端点本身紧贴肋板（未通过全长喷嘴检查），先行沿笛卡尔空间平滑脱缝
    if not qa_full_noz:
        ch_a = _find_cartesian_escape_chain(
            qa_orig, u_outer_map, T_link0, T_l0_inv, T_base, pose_map, poly_half,
            dog_m, dog_mp, kin, torch_g, com_eval, aud, min_clr_mm, allow_first_weld_mode=True,
        )
        if ch_a:
            peel_prefix = [qa_orig] + ch_a[:-1]
            qa = ch_a[-1]
            qa_full_noz = True
            ca, ta, ma = _audit_escape_chain(qa_orig, ch_a, allow_first_weld=True)
            peel_clr, peel_tip, peel_mgn = min(peel_clr, ca), min(peel_tip, ta), min(peel_mgn, ma)
    if not qb_full_noz:
        ch_b = _find_cartesian_escape_chain(
            qb_orig, u_outer_map, T_link0, T_l0_inv, T_base, pose_map, poly_half,
            dog_m, dog_mp, kin, torch_g, com_eval, aud, min_clr_mm, allow_first_weld_mode=True,
        )
        if ch_b:
            peel_suffix = list(reversed(ch_b[:-1])) + [qb_orig]
            qb = ch_b[-1]
            qb_full_noz = True
            cb, tb, mb = _audit_escape_chain(qb_orig, ch_b, allow_first_weld=True)
            peel_clr, peel_tip, peel_mgn = min(peel_clr, cb), min(peel_tip, tb), min(peel_mgn, mb)

    def _finish(mode_tag: str, core_knots: Sequence[np.ndarray], c_v: float, t_v: float, m_v: float) -> Dict[str, Any]:
        full_knots = list(peel_prefix) + list(core_knots) + list(peel_suffix)
        return _pack_transit_result(
            from_label, to_label, mode_tag, full_knots,
            min(c_v, peel_clr), min(t_v, peel_tip), min(m_v, peel_mgn),
            T_link0, T_wp_map, kin, torch_g,
        )

    # 1. 优先尝试直接直线过渡（先 ESDF 粗筛，通过后立刻 100% 精确复检）
    ok_d_fast, _, _, _, o_d_f, dq_d_f = _polyline_safe_with_com(
        [qa, qb], T_link0, T_base, T_base_inv, pose_map, poly_half,
        dog_m, dog_mp, arm_mount_xy, u_outer_dog, kin, com_eval, aud, min_clr_mm,
        step_rad=0.11, start_full_noz=qa_full_noz, end_full_noz=qb_full_noz, exact_fcl=False,
    )
    direct_best = None
    if ok_d_fast:
        ok_d, c_d, t_d, m_d, o_d, dq_d = _polyline_safe_with_com(
            [qa, qb], T_link0, T_base, T_base_inv, pose_map, poly_half,
            dog_m, dog_mp, arm_mount_xy, u_outer_dog, kin, com_eval, aud, min_clr_mm,
            step_rad=0.06, start_full_noz=qa_full_noz, end_full_noz=qb_full_noz, exact_fcl=True,
        )
        if ok_d:
            direct_best = ('direct', [qa, qb], c_d, t_d, m_d, o_d, dq_d)
            if dq_d <= 1.8 or o_d >= -0.02:
                return _finish('direct', [qa, qb], c_d, t_d, m_d)

    # 2. 分级紧凑收肘 / 外侧悬停 / 对称正负肘 + 周期对齐 J5 中转候选
    lo_pad = kin.q_lo + 0.02
    hi_pad = kin.q_hi - 0.02

    def _clip_q(qv: Sequence[float]) -> np.ndarray:
        return np.clip(np.asarray(qv, dtype=np.float64), lo_pad, hi_pad)

    def _near_j5_safe(j5_ref: float, sign_pref: float = 1.0) -> float:
        """找距离 j5_ref 最近的安全 ±90° (mod 360°) 腕角，彻底避免 J5 跨 180° 甩入狗背。"""
        base = math.radians(90.0 * sign_pref)
        cands = [base + k * 2.0 * math.pi for k in (-2, -1, 0, 1, 2)]
        cands = [v for v in cands if lo_pad[4] <= v <= hi_pad[4]]
        return min(cands, key=lambda v: abs(v - float(j5_ref))) if cands else float(qh[4])

    def _make_tuck(
        j1_val: float,
        high_lift: bool = False,
        j5_val: Optional[float] = None,
        j6_val: float = 0.0,
        pos_elbow: bool = False,
    ) -> np.ndarray:
        j5_use = _near_j5_safe(0.5 * (float(qa[4]) + float(qb[4])), +1.0) if j5_val is None else float(j5_val)
        if pos_elbow:
            # 对称正肘紧凑收臂（适配 J3 > 0 分支，无需经 J3=0° 伸直翻转！）
            if high_lift:
                tail = [math.radians(78.0), math.radians(108.0), math.radians(84.0), j5_use, float(j6_val)]
            else:
                tail = [math.radians(60.0), math.radians(122.0), math.radians(88.0), j5_use, float(j6_val)]
        else:
            if high_lift:
                tail = [math.radians(104.0), math.radians(-110.0), math.radians(96.0), j5_use, float(j6_val)]
            else:
                tail = [float(qh[1]), float(qh[2]), float(qh[3]), j5_use, float(j6_val)]
        return _clip_q([float(j1_val)] + tail)

    j1_out_near = float(unwrap_joint_vec_to_ref(qa, [j1_outer, 0, 0, 0, 0, 0], kin)[0])
    j1_m = 0.5 * (float(qa[0]) + float(qb[0]))
    mid_v = 0.5 * (qa + qb)
    qh_al = unwrap_joint_vec_to_ref(qa, qh, kin, prefer_outer_j1_rad=j1_outer)
    prefer_pos_elbow = (float(qa[2]) > 0.0 and float(qb[2]) > 0.0)
    j5_mid_near = _near_j5_safe(0.5 * (float(qa[4]) + float(qb[4])), -1.0 if (math.sin(float(qa[4])) + math.sin(float(qb[4]))) < 0.0 else +1.0)
    j6_mid_safe = float(np.clip(0.5 * (float(qa[5]) + float(qb[5])), math.radians(-220.0), math.radians(40.0)))
    if _j6_crosses_cable_wall(float(qa[5]), j6_mid_safe) or _j6_crosses_cable_wall(j6_mid_safe, float(qb[5])):
        j6_mid_safe = 0.0

    def _rank_score(outer_sc: float, tot_dq: float, clr_mm: float, tip_deg: float) -> float:
        return 1.50 * outer_sc - 0.38 * tot_dq + 0.015 * min(clr_mm, 35.0) + 0.03 * min(tip_deg, 35.0)

    def _search_tier(cands_tier: Sequence[Tuple[str, List[np.ndarray]]], max_hits: int = 2) -> Optional[Dict[str, Any]]:
        found: List[Tuple[float, str, List[np.ndarray]]] = []
        for mode_tag, knots in cands_tier:
            ok_f, c_v, t_v, m_v, o_v, dq_v = _polyline_safe_with_com(
                knots, T_link0, T_base, T_base_inv, pose_map, poly_half,
                dog_m, dog_mp, arm_mount_xy, u_outer_dog, kin, com_eval, aud, min_clr_mm,
                step_rad=0.16, start_full_noz=qa_full_noz, end_full_noz=qb_full_noz, exact_fcl=False,
            )
            if ok_f:
                found.append((_rank_score(o_v, dq_v, c_v, t_v), mode_tag, knots))
                if len(found) >= max_hits:
                    break
        if direct_best is not None:
            found.append((_rank_score(direct_best[5], direct_best[6], direct_best[2], direct_best[3]), direct_best[0], direct_best[1]))
        found.sort(key=lambda x: x[0], reverse=True)
        for _, m_tag, k_list in found:
            ok_ex, c_ex, t_ex, m_ex, _, _ = _polyline_safe_with_com(
                k_list, T_link0, T_base, T_base_inv, pose_map, poly_half,
                dog_m, dog_mp, arm_mount_xy, u_outer_dog, kin, com_eval, aud, min_clr_mm,
                step_rad=0.08, start_full_noz=qa_full_noz, end_full_noz=qb_full_noz, exact_fcl=True,
            )
            if ok_ex:
                return _finish(m_tag, k_list, c_ex, t_ex, m_ex)
        return None

    # 抬肘方向自动朝向 J2 = 90°（正上方竖直，彻底避免压向狗背 q25_body）
    dj2_up = 0.25 if float(mid_v[1]) < math.radians(90.0) else -0.25
    q_vert_mid = _clip_q([j1_m, math.radians(90.0), float(mid_v[2]) * 0.85, float(mid_v[3]), float(mid_v[4]), j6_mid_safe])

    # Tier 2a：高频高优外侧/对称收肘路径（自动适配当前肘向与 J5 周期）
    tier2a: List[Tuple[str, List[np.ndarray]]] = [
        ('lift_up_mid', [qa, _clip_q(mid_v + np.array([0.0, dj2_up, -0.15 * np.sign(float(mid_v[2]) or 1.0), 0.0, 0.0, 0.0])), qb]),
        ('lift_vert_mid', [qa, q_vert_mid, qb]),
        ('lift_mid', [qa, unwrap_joint_vec_to_ref(qa, _clip_q(mid_v + np.array([0.0, -0.22, 0.18, 0.0, 0.0, 0.0])), kin, j1_outer), qb]),
        ('lift_mid_alt', [qa, unwrap_joint_vec_to_ref(qa, _clip_q(mid_v + np.array([0.0, 0.18, -0.22, 0.0, 0.0, 0.0])), kin, j1_outer), qb]),
        ('outer_tuck_side', [qa, _make_tuck(j1_out_near, False, j5_mid_near, j6_mid_safe, pos_elbow=prefer_pos_elbow), qb]),
        ('outer_tuck_mid', [qa, _make_tuck(j1_m, False, j5_mid_near, j6_mid_safe, pos_elbow=prefer_pos_elbow), qb]),
        ('outer_tuck_mid_hi', [qa, _make_tuck(j1_m, True, j5_mid_near, j6_mid_safe, pos_elbow=prefer_pos_elbow), qb]),
        ('tuck_turn_untuck', [qa, _make_tuck(qa[0], False, j5_mid_near, j6_mid_safe, pos_elbow=(float(qa[2]) > 0.0)), _make_tuck(qb[0], False, j5_mid_near, j6_mid_safe, pos_elbow=(float(qb[2]) > 0.0)), qb]),
        ('tuck_turn_untuck_hi', [qa, _make_tuck(qa[0], True, j5_mid_near, j6_mid_safe, pos_elbow=(float(qa[2]) > 0.0)), _make_tuck(qb[0], True, j5_mid_near, j6_mid_safe, pos_elbow=(float(qb[2]) > 0.0)), qb]),
        ('home_hub', [qa, qh_al, qb]),
    ]
    if abs(float(qb[0]) - float(qa[0])) > 1.8:
        tier2a.insert(6, ('tuck_outer_turn', [qa, _make_tuck(qa[0], False, j5_mid_near, j6_mid_safe, pos_elbow=(float(qa[2]) > 0.0)), _make_tuck(j1_out_near, False, j5_mid_near, j6_mid_safe, pos_elbow=prefer_pos_elbow), _make_tuck(qb[0], False, j5_mid_near, j6_mid_safe, pos_elbow=(float(qb[2]) > 0.0)), qb]))

    res_2a = _search_tier(tier2a, max_hits=2)
    if res_2a is not None:
        return res_2a

    # Tier 2a-escape：若常规直连与收肘受阻（常见于相机仅距狗背 6mm 或喷嘴在窄筋槽内的端点），
    # 自动将起止两端沿笛卡尔空间 +Z/外侧 拉入高空开阔区后再直接连接或高空收肘转腰！
    if not peel_prefix:
        ch_a2 = _find_cartesian_escape_chain(
            qa, u_outer_map, T_link0, T_l0_inv, T_base, pose_map, poly_half,
            dog_m, dog_mp, kin, torch_g, com_eval, aud, min_clr_mm, allow_first_weld_mode=False,
        )
        if ch_a2:
            ca2, ta2, ma2 = _audit_escape_chain(qa, ch_a2, allow_first_weld=False)
            peel_prefix = [qa] + ch_a2[:-1]
            qa = ch_a2[-1]
            peel_clr, peel_tip, peel_mgn = min(peel_clr, ca2), min(peel_tip, ta2), min(peel_mgn, ma2)
    if not peel_suffix:
        ch_b2 = _find_cartesian_escape_chain(
            qb, u_outer_map, T_link0, T_l0_inv, T_base, pose_map, poly_half,
            dog_m, dog_mp, kin, torch_g, com_eval, aud, min_clr_mm, allow_first_weld_mode=False,
        )
        if ch_b2:
            cb2, tb2, mb2 = _audit_escape_chain(qb, ch_b2, allow_first_weld=False)
            peel_suffix = list(reversed(ch_b2[:-1])) + [qb]
            qb = ch_b2[-1]
            peel_clr, peel_tip, peel_mgn = min(peel_clr, cb2), min(peel_tip, tb2), min(peel_mgn, mb2)

    if peel_prefix or peel_suffix:
        # 脱廊进入高空开阔区后，刷新中点与肘向/腕角，优先直连与紧凑收肘（极速 0.05s 命中）
        j1_m = 0.5 * (float(qa[0]) + float(qb[0]))
        mid_v = 0.5 * (qa + qb)
        prefer_pos_elbow = (float(qa[2]) > 0.0 and float(qb[2]) > 0.0)
        j5_mid_near = _near_j5_safe(0.5 * (float(qa[4]) + float(qb[4])), -1.0 if (math.sin(float(qa[4])) + math.sin(float(qb[4]))) < 0.0 else +1.0)
        j6_mid_safe = float(np.clip(0.5 * (float(qa[5]) + float(qb[5])), math.radians(-220.0), math.radians(40.0)))
        if _j6_crosses_cable_wall(float(qa[5]), j6_mid_safe) or _j6_crosses_cable_wall(j6_mid_safe, float(qb[5])):
            j6_mid_safe = 0.0
        esc_cands: List[Tuple[str, List[np.ndarray]]] = [
            ('cartesian_escape_direct', [qa, qb]),
            ('cartesian_escape_tuck_mid', [qa, _make_tuck(j1_m, True, j5_mid_near, j6_mid_safe, pos_elbow=prefer_pos_elbow), qb]),
            ('cartesian_escape_tuck_side', [qa, _make_tuck(j1_out_near, True, j5_mid_near, j6_mid_safe, pos_elbow=prefer_pos_elbow), qb]),
            ('cartesian_escape_tuck_turn', [qa, _make_tuck(qa[0], True, j5_mid_near, j6_mid_safe, pos_elbow=(float(qa[2]) > 0.0)), _make_tuck(qb[0], True, j5_mid_near, j6_mid_safe, pos_elbow=(float(qb[2]) > 0.0)), qb]),
            ('cartesian_escape_home', [qa, qh_al, qb]),
        ]
        res_esc = _search_tier(esc_cands, max_hits=1)
        if res_esc is not None:
            return res_esc

    # Tier 2b：精简高命中率跨肘/跨腕姿与抬臂脱开候选（两端先抬向 J2=90° 远离狗背/工件，再经顶部高姿态转腰）
    tier2b: List[Tuple[str, List[np.ndarray]]] = []
    q_up_a = _clip_q([qa[0], math.radians(92.0), float(qa[2]) * 0.80, float(qa[3]), float(qa[4]), float(qa[5])])
    q_up_b = _clip_q([qb[0], math.radians(92.0), float(qb[2]) * 0.80, float(qb[3]), float(qb[4]), float(qb[5])])
    q_top_a = _make_tuck(qa[0], True, _near_j5_safe(float(qa[4]), +1.0), j6_mid_safe, pos_elbow=(float(qa[2]) > 0.0))
    q_top_b = _make_tuck(qb[0], True, _near_j5_safe(float(qb[4]), +1.0), j6_mid_safe, pos_elbow=(float(qb[2]) > 0.0))
    q_sky = _clip_q([j1_out_near, math.radians(90.0), math.radians(-85.0 if not prefer_pos_elbow else 85.0), math.radians(90.0), j5_mid_near, j6_mid_safe])
    tier2b.append(('lift_up_direct', [qa, q_up_a, q_up_b, qb]))
    tier2b.append(('lift_up_sky', [qa, q_up_a, q_sky, q_up_b, qb]))
    tier2b.append(('lift_up_tuck_turn', [qa, q_up_a, q_top_a, q_top_b, q_up_b, qb]))
    tier2b.append(('lift_up_home', [qa, q_up_a, qh_al, q_up_b, qb]))
    # 跨正负肘转换（J3 从 -120° 翻到 +110°）：先在 J2=90° 高空缩臂转腰并安全过肘
    q_sky_neg = _clip_q([j1_out_near, math.radians(95.0), math.radians(-90.0), math.radians(90.0), _near_j5_safe(float(qa[4]), +1.0), 0.0])
    q_sky_pos = _clip_q([j1_out_near, math.radians(85.0), math.radians(90.0), math.radians(90.0), _near_j5_safe(float(qb[4]), +1.0), 0.0])
    tier2b.append(('elbow_flip_sky', [qa, q_up_a, q_sky_neg, q_sky_pos, q_up_b, qb]))
    tier2b.append(('elbow_flip_sky_rev', [qa, q_up_a, q_sky_pos, q_sky_neg, q_up_b, qb]))

    res_2b = _search_tier(tier2b, max_hits=1)
    if res_2b is not None:
        return res_2b

    # 3. 确定性 6-DoF RRT-Connect（覆盖当前正负肘与全部 J5 周期，建树 ESDF 加速 + 终稿 100% 精确复检）
    seed_bytes = hashlib.sha256(f'{from_label}->{to_label}'.encode('utf-8')).digest()
    rng = np.random.default_rng(int.from_bytes(seed_bytes[:4], 'little'))
    lo = np.maximum(lo_pad, np.minimum(np.minimum(qa, qb), qh_al) - 1.4)
    hi = np.minimum(hi_pad, np.maximum(np.maximum(qa, qb), qh_al) + 1.4)
    j6_min_end = min(float(qa[5]), float(qb[5]))
    j6_max_end = max(float(qa[5]), float(qb[5]))
    lo[5] = max(float(lo_pad[5]), min(j6_min_end - 0.1, math.radians(-260.0)))
    hi[5] = min(float(hi_pad[5]), max(j6_max_end + 0.1, math.radians(80.0)))

    tree_a: List[Tuple[np.ndarray, int]] = [(qa.copy(), -1)]
    tree_b: List[Tuple[np.ndarray, int]] = [(qb.copy(), -1)]
    step_ext = 0.45

    def _trace(tree: List[Tuple[np.ndarray, int]], idx: int) -> List[np.ndarray]:
        path: List[np.ndarray] = []
        cur = idx
        while cur >= 0:
            path.append(tree[cur][0])
            cur = tree[cur][1]
        path.reverse()
        return path

    for it in range(320):
        if it % 5 == 0:
            q_rand = qb if (it % 10 == 0) else qa
        elif it % 5 == 1:
            j1_s = float(j1_out_near + rng.uniform(-1.1, 1.1))
            j3_s = float(rng.choice([-1.8, 1.8]) + rng.uniform(-0.4, 0.4))
            j2_s = math.radians(105.0 if j3_s < 0.0 else 75.0) + float(rng.uniform(-0.35, 0.35))
            j5_s = float(rng.choice([j5_mid_near, float(qa[4]), float(qb[4])]) + rng.uniform(-0.5, 0.5))
            q_rand = _clip_q([
                j1_s, j2_s, j3_s,
                float(math.radians(90.0) + rng.uniform(-0.7, 0.7)),
                j5_s,
                float(rng.uniform(lo[5], hi[5])),
            ])
        else:
            q_rand = rng.uniform(lo, hi)

        ta, tb = (tree_a, tree_b) if (it % 2 == 0) else (tree_b, tree_a)
        near_i = int(np.argmin([float(np.linalg.norm(n[0] - q_rand)) for n in ta]))
        q_near = ta[near_i][0]
        diff = q_rand - q_near
        d_n = float(np.linalg.norm(diff))
        cur_step = 0.20 if near_i == 0 else step_ext
        q_new = q_rand if d_n <= cur_step else (q_near + diff * (cur_step / max(d_n, 1e-9)))
        is_root_a = (it % 2 == 0 and near_i == 0)
        is_root_b = (it % 2 == 1 and near_i == 0)
        ok_e, _, _, _, _ = _segment_safe_with_com(
            q_near, q_new, T_link0, T_base, T_base_inv, pose_map, poly_half,
            dog_m, dog_mp, arm_mount_xy, u_outer_dog, kin, com_eval, aud, min_clr_mm,
            step_rad=0.18,
            start_full_noz=(qa_full_noz if is_root_a else (qb_full_noz if is_root_b else True)),
            exact_fcl=False,
        )
        if not ok_e:
            continue
        new_i = len(ta)
        ta.append((q_new, near_i))

        near_b = int(np.argmin([float(np.linalg.norm(n[0] - q_new)) for n in tb]))
        ok_c, _, _, _, _ = _segment_safe_with_com(
            q_new, tb[near_b][0], T_link0, T_base, T_base_inv, pose_map, poly_half,
            dog_m, dog_mp, arm_mount_xy, u_outer_dog, kin, com_eval, aud, min_clr_mm,
            step_rad=0.18,
            end_full_noz=(qb_full_noz if (it % 2 == 0 and near_b == 0) else (qa_full_noz if (it % 2 == 1 and near_b == 0) else True)),
            exact_fcl=False,
        )
        if ok_c:
            pa = _trace(ta, new_i)
            pb = _trace(tb, near_b)
            pb.reverse()
            full = (pa + pb) if (it % 2 == 0) else (list(reversed(pb)) + list(reversed(pa)))
            # 贪心捷径平滑
            clean = [full[0]]
            i_cur = 0
            while i_cur < len(full) - 1:
                j_try = len(full) - 1
                while j_try > i_cur + 1:
                    ok_s, _, _, _, _ = _segment_safe_with_com(
                        full[i_cur], full[j_try], T_link0, T_base, T_base_inv, pose_map, poly_half,
                        dog_m, dog_mp, arm_mount_xy, u_outer_dog, kin, com_eval, aud, min_clr_mm,
                        step_rad=0.10,
                        start_full_noz=(qa_full_noz if i_cur == 0 else True),
                        end_full_noz=(qb_full_noz if j_try == len(full) - 1 else True),
                        exact_fcl=False,
                    )
                    if ok_s:
                        break
                    j_try -= 1
                clean.append(full[j_try])
                i_cur = j_try

            ok_r, c_r, t_r, m_r, _, _ = _polyline_safe_with_com(
                clean, T_link0, T_base, T_base_inv, pose_map, poly_half,
                dog_m, dog_mp, arm_mount_xy, u_outer_dog, kin, com_eval, aud, min_clr_mm, step_rad=0.06,
                start_full_noz=qa_full_noz, end_full_noz=qb_full_noz, exact_fcl=True,
            )
            if ok_r:
                return _finish('rrt_connect', clean, c_r, t_r, m_r)

    # 极端兜底：回到紧凑中转位并记录真实测得的最小间隙与稳定角（便于审计门禁真实暴露异常）
    fallback_knots = [qa, _make_tuck(qa[0], True, j5_mid_near, j6_mid_safe, pos_elbow=(float(qa[2]) > 0.0)), qh_al, _make_tuck(qb[0], True, j5_mid_near, j6_mid_safe, pos_elbow=(float(qb[2]) > 0.0)), qb]
    _, c_fb, t_fb, m_fb, _, _ = _polyline_safe_with_com(
        fallback_knots, T_link0, T_base, T_base_inv, pose_map, poly_half,
        dog_m, dog_mp, arm_mount_xy, u_outer_dog, kin, com_eval, aud, min_clr_mm, step_rad=0.08,
        start_full_noz=qa_full_noz, end_full_noz=qb_full_noz, exact_fcl=True,
    )
    return _finish('fallback_tuck', fallback_knots, c_fb, t_fb, m_fb)


def _pack_transit_result(
    from_label: str,
    to_label: str,
    via_mode: str,
    knots: Sequence[np.ndarray],
    min_clr_mm: float,
    min_tip_deg: float,
    min_mgn_m: float,
    T_link0: np.ndarray,
    T_wp_map: np.ndarray,
    kin: Zu7Kinematics,
    torch_g: BentTorchSensorModel,
) -> Dict[str, Any]:
    """将验证通过的折线加密并打包为 ArmTransitTrajectory 字典。"""
    dense_qs = _densify_transit_knots(knots, max_step_rad=0.14)
    tcp_wps = _waypoints_to_tcp_wp_xyz_rpy(dense_qs, T_link0, T_wp_map, kin, torch_g)
    return {
        'from_label': str(from_label),
        'to_label': str(to_label),
        'via_mode': str(via_mode),
        'num_waypoints': len(dense_qs),
        'waypoints_q_rad': [[round(float(v), 6) for v in q] for q in dense_qs],
        'waypoints_tcp_pose_wp': tcp_wps,
        'min_fcl_clearance_mm': round(float(min_clr_mm), 3),
        'min_tip_angle_deg': round(float(min_tip_deg), 2),
        'min_margin_m': round(float(min_mgn_m), 4),
    }


def plan_station_all_weld_transits(
    station_dict: Dict[str, Any],
    wp_obb: Sequence[float],
    T_wp_map: np.ndarray,
    cfg: Dict[str, Any],
    kin: Zu7Kinematics,
    torch_g: BentTorchSensorModel,
    com_eval: WholeBodyCoM,
    aud: ComponentCollisionAuditor,
) -> None:
    """为单个焊接站位的全部焊缝任务按最终执行顺序完成：
      1. 整段焊缝关节角 J1/J5/J6 连续防甩动解缠（衔接 CAPn -> WELD1 -> ... -> WELDk）；
      2. 逐任务规划 100% 无碰且防失稳的空程过渡轨迹 `transit_from_prev`；
      3. 规划站末全部焊接完成后返回折叠收臂位 `home_q` 的安全归位轨迹 `return_home_transit`；
      4. 同步刷新站级 `min_fcl_clearance_mm` 与 `stability` 指标。
    """
    weld_tasks = station_dict.get('weld_tasks') or []
    if not weld_tasks:
        return

    pose_map = station_dict['dog_pose_map_xyyaw']
    mode = station_dict['stance']
    arm_xyz = cfg['robot']['dog_to_arm_xyz_m']
    arm_rpy = cfg['robot']['dog_to_arm_rpy_rad']
    base_off = cfg['arm_model']['kinematics'].get('base_offset_m', [0.0, 0.0, 0.0])
    q_home = np.radians(np.asarray(cfg['robot']['home_q_deg'], dtype=np.float64))

    T_base, T_link0, _, T_base_inv, _, legs, poly = make_station_transforms(
        pose_map, mode, arm_xyz, arm_rpy, base_off,
    )
    dog_m, dog_mp = com_eval.precompute_dog(T_base, legs)
    u_outer = compute_outer_side_dir_dog(pose_map, wp_obb, arm_xyz)
    arm_xy = np.asarray(arm_xyz[:2], dtype=np.float64)

    # 确定阶段三起始关节角：优先无缝衔接阶段二最后一个采集视点 CAPn
    cap = station_dict.get('capture_plan')
    if isinstance(cap, dict) and cap.get('viewpoints'):
        last_vp = cap['viewpoints'][-1]
        q_cur = np.asarray(last_vp['q_rad'], dtype=np.float64)
        prev_label = str(last_vp.get('view_id', 'CAP_LAST'))
    else:
        q_cur = q_home.copy()
        prev_label = 'HOME'

    all_clrs: List[float] = []
    all_tips: List[float] = []
    all_mgns: List[float] = []

    if isinstance(cap, dict):
        all_clrs.append(float(cap.get('min_fcl_clearance_mm', 999.0)))
        all_tips.append(float(cap.get('min_tip_angle_deg', 90.0)))

    for idx_t, wt in enumerate(weld_tasks, start=1):
        to_label = str(wt.get('task_id') or f"{station_dict.get('station_id', 'ST')}-WELD{idx_t}")
        j1_outer = find_outer_side_j1_rad(u_outer, T_base_inv, T_link0, arm_xy, kin, float(q_cur[0]))
        # 1. 先做整段焊缝关节角 2π 周期就近解缠（彻底避免采集完或切换焊缝时 360° 甩臂）
        unwrap_weld_task_joints_to_ref(wt, q_cur, kin, prefer_outer_j1_rad=j1_outer)

        q_app = np.asarray(wt['approach_pose']['q_rad'], dtype=np.float64)
        # 2. 规划由前驱末位 -> 本焊缝 approach_pose 的 100% 无碰防失稳空程过渡轨迹
        tr = plan_safe_arm_transit(
            q_cur, q_app, q_home, prev_label, to_label,
            pose_map, T_base, T_link0, T_wp_map, poly, dog_m, dog_mp, u_outer,
            cfg, kin, torch_g, com_eval, aud, exact_goal=True,
        )
        # 若跨 J5=0° 导致触发兜底，尝试将整条焊缝的 J5 平移 ±2π 绕行开放侧 ±180° 再重算
        if tr['via_mode'] == 'fallback_tuck':
            for dk5 in (1, -1):
                q_try_ref = q_cur.copy()
                q_try_ref[4] = float(q_app[4]) + dk5 * 2.0 * math.pi
                unwrap_weld_task_joints_to_ref(wt, q_try_ref, kin, prefer_outer_j1_rad=j1_outer)
                q_app_alt = np.asarray(wt['approach_pose']['q_rad'], dtype=np.float64)
                if abs(float(q_app_alt[4] - q_app[4])) < 1.0:
                    continue
                tr_alt = plan_safe_arm_transit(
                    q_cur, q_app_alt, q_home, prev_label, to_label,
                    pose_map, T_base, T_link0, T_wp_map, poly, dog_m, dog_mp, u_outer,
                    cfg, kin, torch_g, com_eval, aud, exact_goal=True,
                )
                if tr_alt['via_mode'] != 'fallback_tuck':
                    tr = tr_alt
                    break
                # 还原并继续尝试
                unwrap_weld_task_joints_to_ref(wt, q_cur, kin, prefer_outer_j1_rad=j1_outer)
        wt['transit_from_prev'] = tr

        all_clrs.extend([float(wt.get('min_fcl_clearance_mm', 999.0)), float(tr['min_fcl_clearance_mm'])])
        all_tips.extend([float(wt.get('min_tip_angle_deg', 90.0)), float(tr['min_tip_angle_deg'])])
        all_mgns.extend([float(wt.get('min_margin_m', 0.5)), float(tr['min_margin_m'])])

        q_cur = np.asarray(wt['retract_pose']['q_rad'], dtype=np.float64)
        prev_label = to_label

    # 3. 规划本站最后一条焊缝撤回位 -> 折叠收臂位 home_q 的安全归位轨迹
    ret_home = plan_safe_arm_transit(
        q_cur, q_home, q_home, prev_label, 'HOME',
        pose_map, T_base, T_link0, T_wp_map, poly, dog_m, dog_mp, u_outer,
        cfg, kin, torch_g, com_eval, aud, exact_goal=True,
    )
    station_dict['return_home_transit'] = ret_home
    all_clrs.append(float(ret_home['min_fcl_clearance_mm']))
    all_tips.append(float(ret_home['min_tip_angle_deg']))
    all_mgns.append(float(ret_home['min_margin_m']))

    # 4. 刷新站级最严安全指标（涵盖采集 + 全部焊缝 + 全部空程过渡 + 安全归位）
    min_f = min(all_clrs) if all_clrs else float(station_dict.get('min_fcl_clearance_mm', 999.0))
    min_t = min(all_tips) if all_tips else float(station_dict['stability']['min_tip_angle_deg'])
    min_m = min(all_mgns) if all_mgns else float(station_dict['stability']['min_margin_m'])
    station_dict['min_fcl_clearance_mm'] = round(float(min_f), 3)
    st_stab = station_dict.get('stability') or {}
    st_stab['min_tip_angle_deg'] = round(float(min_t), 2)
    st_stab['min_margin_m'] = round(float(min_m), 4)
    if min_t < com_eval.work_min_tip or min_m < com_eval.work_min_margin:
        st_stab['status'] = 'UNSTABLE'
    elif min_t >= com_eval.warn_tip and min_m >= com_eval.warn_margin:
        st_stab['status'] = 'STABLE'
    else:
        st_stab['status'] = 'WARN'
    station_dict['stability'] = st_stab
