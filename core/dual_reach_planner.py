"""
================================================================================
文件：core/dual_reach_planner.py
用途：单工件三阶段离线全局规划核心：
      - 阶段一（机器狗点位）：狗背居中装臂 + 侧停/正停/45°角位五档多站姿择优；
      - 阶段二（采集点位）：每站自动在相机可视范围内选取 n 个高工件覆盖率、高几何
        特征点云采集配准点位并规划无碰撞/无自碰机械臂过渡轨迹；
      - 阶段三（焊接轨迹）：按工艺焊缝顺序为每条负责焊段规划 100% 精确 17 部件 FCL
        复核通过的等弧长连续焊接轨迹（approach / weld / retract）；
      同时输出 2×2 双口径覆盖率与 7 类不可达归因。
================================================================================
"""
import math
import multiprocessing as mp
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# Windows Conda 未显式 activate 时，spawn 子进程需预先补齐 Library\bin 以加载 OpenBLAS/VTK DLL
if sys.platform == 'win32':
    _conda_lib = os.path.join(sys.prefix, 'Library', 'bin')
    if os.path.isdir(_conda_lib):
        os.environ['PATH'] = _conda_lib + os.pathsep + os.environ.get('PATH', '')
        if hasattr(os, 'add_dll_directory'):
            os.add_dll_directory(_conda_lib)

import numpy as np

from shared.enums import STANCE_ZH, UNREACHABLE_REASON_ORDER, UNREACHABLE_REASON_ZH
from .capture_planner import extract_workpiece_surface_features, plan_station_capture_viewpoints
from .collision import ComponentCollisionAuditor
from .config_loader import ConfigProcessResolver
from .interfaces import WeldTrajectorySolverSlot
from .kinematics_zu7 import Zu7Kinematics
from .nav2d import dog_pose_valid, extract_env_obbs_2d, outward_dir, plan_transit_path_map, staging_pose
from .q2b_posture import STANCE_MODES, WholeBodyCoM, make_station_transforms
from .scan_planner import build_azimuth_process_frame, build_process_frame
from .station_transit_planner import compute_outer_side_dir_dog
from .torch_sensor import BentTorchSensorModel
from .transforms import inv_T, map_xyyaw_to_wp, unit, wp_pt_to_map
from .weld_traj_planner import plan_segment_weld_trajectory

# 多进程子进程只读上下文（fork/spawn 均兼容）
_W_CTX: Dict[str, Any] = {}


def polyline_length(pts: np.ndarray) -> float:
    """计算折线总弧长（m）。"""
    if len(pts) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def seam_edge_lengths(P: np.ndarray) -> np.ndarray:
    """计算焊缝折线逐边长度数组（长度 N-1）。"""
    if len(P) < 2:
        return np.zeros(0, dtype=np.float64)
    return np.linalg.norm(np.diff(P, axis=0), axis=1)


def indices_length(P: np.ndarray, idxs: Sequence[int]) -> float:
    """计算给定有序索引子集形成的连续弧长（m）。"""
    if len(idxs) < 2:
        return 0.0
    arr = P[list(idxs)]
    return float(np.sum(np.linalg.norm(np.diff(arr, axis=0), axis=1)))


def split_exposed_chunks(exposed: Sequence[bool]) -> List[List[int]]:
    """将布尔外露掩码切分为连续外露索引段列表。"""
    chunks: List[List[int]] = []
    cur: List[int] = []
    for i, ok in enumerate(exposed):
        if ok:
            cur.append(i)
        else:
            if cur:
                chunks.append(cur)
                cur = []
    if cur:
        chunks.append(cur)
    return chunks


def get_workpiece_seams_raw(seams_raw: Dict[str, Any], wid: str) -> List[Dict[str, Any]]:
    """兼容 real_seams.json（workpieces 为列表）与字典格式，提取指定工件原始焊缝列表。"""
    wps = seams_raw.get('workpieces', [])
    if isinstance(wps, dict):
        return list(wps[wid]['seams'])
    for item in wps:
        if item.get('id') == wid:
            return list(item['seams'])
    raise KeyError(f'seams_raw 中未找到工件: {wid}')


def prepare_workpiece_seams(wid: str, cfg: Dict[str, Any], seams_raw: Dict[str, Any]) -> List[Dict[str, Any]]:
    """将 real_seams.json 局部焊缝数据变换到当前 map 摆放系并附加工艺参数与顺序号。"""
    we = cfg['_wp_derived'][wid]
    T_map_wp = we['T_map_wp']
    R_mw = T_map_wp[:3, :3]
    raw_list = get_workpiece_seams_raw(seams_raw, wid)
    resolver = ConfigProcessResolver(cfg)
    seam_ids = [s.get('name') or s.get('id') for s in raw_list]
    order_map = resolver.resolve_order_rank(seam_ids)

    seams_out: List[Dict[str, Any]] = []
    for s in raw_list:
        sid = s.get('name') or s.get('id')
        P_wp = np.asarray(s.get('points') if 'points' in s else s['pts_local'], dtype=np.float64)
        A_wp = np.asarray(s.get('approach_dirs') if 'approach_dirs' in s else s['approach_local'], dtype=np.float64)
        P_map = np.array([wp_pt_to_map(T_map_wp, p) for p in P_wp], dtype=np.float64)
        A_map = np.array([unit(R_mw @ a) for a in A_wp], dtype=np.float64)

        # 计算每点中心差分切向（与 real_seams.json 顺序一致）
        n = len(P_map)
        T_map = np.zeros((n, 3), dtype=np.float64)
        for i in range(n):
            if n == 1:
                T_map[i] = np.array([1.0, 0.0, 0.0])
            elif i == 0:
                T_map[i] = unit(P_map[1] - P_map[0])
            elif i == n - 1:
                T_map[i] = unit(P_map[-1] - P_map[-2])
            else:
                T_map[i] = unit(P_map[i + 1] - P_map[i - 1])

        if 'exposed' in s:
            exposed = [bool(v) for v in s['exposed']]
        else:
            exposed = [not bool(v) for v in s['occluded']]
        edges = seam_edge_lengths(P_map)
        total_len = float(np.sum(edges))
        exposed_edges = [i for i in range(len(edges)) if exposed[i] and exposed[i + 1]]
        exposed_len = float(sum(edges[i] for i in exposed_edges))
        weld_order, prio = order_map[sid]
        proc = resolver.resolve_for_seam(sid)

        seams_out.append({
            'id': sid,
            'workpiece_id': wid,
            'workpiece_frame': we['frame_id'],
            'P_wp': P_wp,
            'P_map': P_map,
            'T_map': T_map,
            'A_map': A_map,
            'exposed': exposed,
            'chunks': split_exposed_chunks(exposed),
            'edges': edges,
            'total_len': total_len,
            'exposed_len': exposed_len,
            'exposed_pts': int(sum(1 for v in exposed if v)),
            'total_pts': n,
            'weld_order': int(weld_order),
            'priority': int(prio),
            'proc': proc,
        })
    return seams_out


def generate_candidate_stations(
    wid: str,
    cfg: Dict[str, Any],
    all_wp_entries: Sequence[Dict[str, Any]],
    quality: str = 'full_precision',
    seams: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[Tuple[Tuple[float, float, float], str]]:
    """在工件精确旋转有向包围盒（OBB）局部系下生成旋转不变候选站位池（四边 + 45°角位 + 焊缝定向对准）。

    无论工件在车间中旋转任意角度，所有候选站位均紧贴工件真实四边与焊缝中点生成，并在
    OBB 局部系内完成确定性去重，彻底消除旋转造成的站位外推与覆盖率下降。
    """
    we = cfg['_wp_derived'][wid]
    cx, cy, wp_yaw, hl, hw = we['wp_obb']
    c_wp, s_wp = math.cos(wp_yaw), math.sin(wp_yaw)

    pcfg = cfg['planner'][quality]
    spacing = float(pcfg['candidate_spacing_m'])
    stance_dists = pcfg.get('stance_dists_m', {})
    stances = list(cfg['stability']['enabled_stances'])
    arm_xyz = cfg['robot']['dog_to_arm_xyz_m']
    deck_z = float(cfg['robot']['deck_top_z_m'])
    env_obbs = extract_env_obbs_2d(cfg)

    nx = max(5, int(round((2.0 * hl + 0.24) / spacing)) + 1)
    ny = max(4, int(round((2.0 * hw + 0.24) / spacing)) + 1)
    lxs = np.linspace(-hl - 0.12, +hl + 0.12, nx)
    lys = np.linspace(-hw - 0.12, +hw + 0.12, ny)

    # 暂存 (local_pose_xyyaw, map_pose_xyyaw, mode)，便于在局部 OBB 系严格旋转不变去重
    local_cands: List[Tuple[Tuple[float, float, float], Tuple[float, float, float], str]] = []

    def _wrap_pi(ang: float) -> float:
        return float((ang + math.pi) % (2.0 * math.pi) - math.pi)

    def add_local_if_ok(lx: float, ly: float, lyaw: float, mode: str) -> None:
        lyaw_w = _wrap_pi(lyaw)
        mx = cx + float(lx) * c_wp - float(ly) * s_wp
        my = cy + float(lx) * s_wp + float(ly) * c_wp
        myaw = _wrap_pi(wp_yaw + lyaw_w)
        # 用未舍入精确浮点坐标做 OBB 合法性校验，消除任意旋转角下的边界舍入抖动
        if dog_pose_valid((mx, my, myaw), mode, all_wp_entries, arm_xyz, deck_z, extra_pad=0.02, arm_pad=0.10, env_boxes=env_obbs):
            map_pose = (round(mx, 5), round(my, 5), round(myaw, 5))
            local_cands.append(((round(float(lx), 5), round(float(ly), 5), round(lyaw_w, 5)), map_pose, mode))

    # 1. 沿旋转后工件真实四边与 45° 角位均匀采样（正停 + 窄侧贴边侧停；偏心装臂时额外覆盖反向侧停使臂侧贴近外缘）
    off_center_arm = math.hypot(float(arm_xyz[0]), float(arm_xyz[1])) > 0.025
    for mode in stances:
        dists = [float(v) for v in stance_dists.get(mode, [0.28, 0.52])]
        for d in dists:
            for lx in lxs:
                # 下边 / 上边：车头垂直正对停站
                add_local_if_ok(float(lx), -(hw + d), +0.5 * math.pi, mode)
                add_local_if_ok(float(lx), +(hw + d), -0.5 * math.pi, mode)
                # 下边 / 上边：窄侧贴边侧停（半宽仅 0.235~0.245 m，不钻工件下方同时最大化有效臂展）
                add_local_if_ok(float(lx), -(hw + d), 0.0, mode)
                add_local_if_ok(float(lx), +(hw + d), 0.0, mode)
                if off_center_arm:
                    add_local_if_ok(float(lx), -(hw + d), math.pi, mode)
                    add_local_if_ok(float(lx), +(hw + d), math.pi, mode)
                    add_local_if_ok(float(lx), -(hw + d), -0.5 * math.pi, mode)
                    add_local_if_ok(float(lx), +(hw + d), +0.5 * math.pi, mode)
            for ly in lys:
                # 左边 / 右边：车头垂直正对停站
                add_local_if_ok(-(hl + d), float(ly), 0.0, mode)
                add_local_if_ok(+(hl + d), float(ly), math.pi, mode)
                # 左边 / 右边：窄侧平行侧停
                add_local_if_ok(-(hl + d), float(ly), +0.5 * math.pi, mode)
                add_local_if_ok(+(hl + d), float(ly), +0.5 * math.pi, mode)
                if off_center_arm:
                    add_local_if_ok(-(hl + d), float(ly), -0.5 * math.pi, mode)
                    add_local_if_ok(+(hl + d), float(ly), -0.5 * math.pi, mode)
                    add_local_if_ok(-(hl + d), float(ly), math.pi, mode)
                    add_local_if_ok(+(hl + d), float(ly), 0.0, mode)
            # 四个角位 45° 斜向站位
            for sx, sy in ((-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)):
                clx = sx * (hl + d * 0.78)
                cly = sy * (hw + d * 0.78)
                add_local_if_ok(clx, cly, math.atan2(-sy, -sx), mode)

    # 2. 焊缝定向对准加密候选：针对每条外露焊缝中点（长缝额外补 1/4 与 3/4 点）沿最近边外侧精准布站
    if pcfg.get('seam_targeted_candidates', True) and seams:
        target_stance_dists: List[Tuple[str, List[float]]] = []
        if 'kneel' in stances:
            target_stance_dists.append(('kneel', [0.28, 0.36, 0.52]))
        for alt_st in ('crouch_lean', 'crouch', 'lean_fwd', 'stand'):
            if alt_st in stances:
                target_stance_dists.append((alt_st, [0.28, 0.38, 0.52]))
                break

        for seam in seams:
            if seam.get('exposed_pts', 0) < 2:
                continue
            P_map = seam['P_map']
            exp_idx = [i for i, ok in enumerate(seam['exposed']) if ok]
            if len(exp_idx) < 2:
                continue
            # 抽样焊缝核心锚点（中点；长缝补四分位点）
            anchor_idxs = [exp_idx[len(exp_idx) // 2]]
            if seam.get('exposed_len', 0.0) >= 0.50 and len(exp_idx) >= 4:
                anchor_idxs.extend([exp_idx[len(exp_idx) // 4], exp_idx[(3 * len(exp_idx)) // 4]])

            for ai in anchor_idxs:
                dx = float(P_map[ai][0]) - cx
                dy = float(P_map[ai][1]) - cy
                tx = max(-hl, min(hl, dx * c_wp + dy * s_wp))
                ty = max(-hw, min(hw, -dx * s_wp + dy * c_wp))
                edge_dists = sorted([
                    (abs(ty + hw), 'bottom'),
                    (abs(hw - ty), 'top'),
                    (abs(tx + hl), 'left'),
                    (abs(hl - tx), 'right'),
                ], key=lambda e: e[0])
                chosen_edges = [edge_dists[0][1]]
                if edge_dists[1][0] - edge_dists[0][0] <= 0.28:
                    chosen_edges.append(edge_dists[1][1])
                for mode, tdists in target_stance_dists:
                    for d in tdists:
                        for edge_name in chosen_edges:
                            if edge_name == 'bottom':
                                add_local_if_ok(tx, -(hw + d), +0.5 * math.pi, mode)
                                add_local_if_ok(tx, -(hw + d), 0.0, mode)
                                if off_center_arm:
                                    add_local_if_ok(tx, -(hw + d), math.pi, mode)
                            elif edge_name == 'top':
                                add_local_if_ok(tx, +(hw + d), -0.5 * math.pi, mode)
                                add_local_if_ok(tx, +(hw + d), 0.0, mode)
                                if off_center_arm:
                                    add_local_if_ok(tx, +(hw + d), math.pi, mode)
                            elif edge_name == 'left':
                                add_local_if_ok(-(hl + d), ty, 0.0, mode)
                                add_local_if_ok(-(hl + d), ty, +0.5 * math.pi, mode)
                                if off_center_arm:
                                    add_local_if_ok(-(hl + d), ty, -0.5 * math.pi, mode)
                            else:
                                add_local_if_ok(+(hl + d), ty, math.pi, mode)
                                add_local_if_ok(+(hl + d), ty, +0.5 * math.pi, mode)
                                if off_center_arm:
                                    add_local_if_ok(+(hl + d), ty, -0.5 * math.pi, mode)

    # 在工件 OBB 局部系中按 (lx, ly, lyaw) 去重，保证任意旋转角度下候选站位池严格刚体同构
    dedup_xy = float(pcfg.get('candidate_dedup_xy_m', 0.07))
    dedup_yaw = float(pcfg.get('candidate_dedup_yaw_rad', 0.18))
    kept_local: List[Tuple[Tuple[float, float, float], str]] = []
    uniq_map: List[Tuple[Tuple[float, float, float], str]] = []
    for lp, mp_pose, m in local_cands:
        dup = False
        for ulp, um in kept_local:
            if um != m:
                continue
            dyaw = abs(_wrap_pi(lp[2] - ulp[2]))
            if math.hypot(lp[0] - ulp[0], lp[1] - ulp[1]) < dedup_xy and dyaw < dedup_yaw:
                dup = True
                break
        if not dup:
            kept_local.append((lp, m))
            uniq_map.append((mp_pose, m))
    return uniq_map


def _init_worker(wid: str, cfg: Dict[str, Any], seams_data: List[Dict[str, Any]], quality: str = 'full_precision') -> None:
    """多进程子进程初始化：构建 FCL/ESDF/VTK 与站位无关的焊接目标 TCP 坐标系缓存。"""
    kin = Zu7Kinematics.from_config(cfg, limit_margin_deg=float(cfg['arm_model']['min_limit_margin_deg']) + 0.5)
    torch_g = BentTorchSensorModel(cfg, kin)
    com_eval = WholeBodyCoM(cfg, torch_g.payload_mass_kg, torch_g.payload_centroid_m)
    aud = ComponentCollisionAuditor(wid, cfg, kin, torch_g, build_esdf=True)
    standoff_m = float(cfg['precision_scan']['scan_standoff_m'])
    # Stage A 全局粗筛仅跑极速 Tier-1（18 预缓存姿态）；精细恒定方位角与二级避障集中到 Stage B 对残余未覆缝定向补全
    enable_tier2 = False

    # 预计算与站位完全无关的 Tier-1 常规 (seam, pt, roll, wa) 焊接目标 TCP 坐标系
    weld_frame_cache: Dict[Tuple[int, int, float, float], np.ndarray] = {}

    for si, s in enumerate(seams_data):
        proc = s['proc']
        if not proc.get('enabled', True):
            continue
        stickout = float(proc['wire_stickout_m'])
        tr_rad = math.radians(float(proc.get('travel_angle_deg', 0.0)))
        P, T, A = s['P_map'], s['T_map'], s['A_map']
        for pi in range(len(P)):
            if not s['exposed'][pi]:
                continue
            for r_deg in proc['roll_deg_candidates']:
                r_rad = math.radians(float(r_deg))
                for wa_deg in proc['work_angle_deg_candidates']:
                    wa_rad = math.radians(float(wa_deg))
                    key = (si, pi, float(r_deg), float(wa_deg))
                    F_weld, _ = build_process_frame(P[pi], T[pi], A[pi], r_rad, wa_rad, tr_rad, z_back_offset_m=stickout)
                    weld_frame_cache[key] = F_weld

    _W_CTX.clear()
    _W_CTX.update({
        'wid': wid,
        'cfg': cfg,
        'kin': kin,
        'torch_g': torch_g,
        'com_eval': com_eval,
        'aud': aud,
        'seams': seams_data,
        'weld_frame_cache': weld_frame_cache,
        'standoff_m': standoff_m,
        'enable_tier2': enable_tier2,
    })


def _search_orientation_runs(
    si: int,
    seam: Dict[str, Any],
    chunk: List[int],
    orient_triples: Sequence[Tuple[float, float, float]],
    is_scan: bool,
    frame_cache: Dict[Tuple[int, int, float, float], np.ndarray],
    fov_cache: Optional[Dict[Tuple[int, int, float, float], bool]],
    fov_hard: bool,
    standoff_m: float,
    T_base: np.ndarray,
    T_link0: np.ndarray,
    T_l0_inv: np.ndarray,
    T_base_inv: np.ndarray,
    pose: Sequence[float],
    poly: Tuple[float, float],
    dog_m: float,
    dog_mp: np.ndarray,
    kin: Zu7Kinematics,
    torch_g: BentTorchSensorModel,
    com_eval: WholeBodyCoM,
    aud: ComponentCollisionAuditor,
    min_clr_mm: float,
    min_sv: float,
) -> List[Tuple[float, Dict[str, Any]]]:
    """在指定 (roll_deg, work_angle_deg, travel_angle_deg) 姿态集合内搜索连续同分支无碰焊段。"""
    proc = seam['proc']
    P, T_arr, A_arr = seam['P_map'], seam['T_map'], seam['A_map']
    max_step = float(proc['max_joint_step_rad'])
    mid_step = float(proc['midpoint_fcl_step_rad'])
    min_seg_len = float(proc['min_segment_length_m'])
    allow_short_full = bool(proc['allow_short_full_seam'])
    stickout = float(proc['wire_stickout_m'])
    base_tr = float(proc.get('travel_angle_deg', 0.0))

    candidates_found: List[Tuple[float, Dict[str, Any]]] = []
    for r_deg, wa_deg, tr_deg in orient_triples:
        r_f, wa_f, tr_f = float(r_deg), float(wa_deg), float(tr_deg)
        use_cache = (abs(tr_f - base_tr) < 1e-6)
        r_rad = math.radians(r_f)
        wa_rad = math.radians(wa_f)
        tr_rad = math.radians(tr_f)
        front_bonus = 1 if abs(r_f) <= 20.0 else 0
        # 优先采用常规倾角，二级大偏转倾角仅在能明显提升覆盖点数/长度时胜出
        tilt_penalty = 0.15 * abs(wa_f) + 0.30 * abs(tr_f - base_tr)

        if is_scan and fov_hard and fov_cache is not None and use_cache:
            has_pair = False
            prev_v = False
            for pi_c in chunk:
                v_c = fov_cache.get((si, pi_c, r_f, wa_f), False)
                if v_c and prev_v:
                    has_pair = True
                    break
                prev_v = v_c
            if not has_pair:
                continue

        active: Dict[int, Dict[str, Any]] = {}
        finished: List[Tuple[int, Dict[str, Any]]] = []

        def flush_bid(bk: int, rec: Dict[str, Any]) -> None:
            if len(rec['idxl']) >= 2:
                finished.append((bk, rec))

        for pt_idx in chunk:
            fkey = (si, pt_idx, r_f, wa_f)
            fov_ok = True if (not is_scan or fov_cache is None) else fov_cache.get(fkey, True)
            if is_scan and fov_hard and not fov_ok:
                for bk, rec in list(active.items()):
                    flush_bid(bk, rec)
                active = {}
                continue

            if use_cache and fkey in frame_cache:
                F_tgt = frame_cache[fkey]
            else:
                F_tgt, _ = build_process_frame(
                    P[pt_idx], T_arr[pt_idx], A_arr[pt_idx],
                    r_rad, wa_rad, tr_rad, z_back_offset_m=stickout,
                )

            sols = (
                torch_g.solve_ik_for_scan_focus(T_l0_inv @ F_tgt, standoff_m)
                if is_scan else
                torch_g.solve_ik_for_tcp(T_l0_inv @ F_tgt)
            )
            if not sols:
                for bk, rec in list(active.items()):
                    flush_bid(bk, rec)
                active = {}
                continue

            next_active: Dict[int, Dict[str, Any]] = {}
            for q_sol, bid in sols:
                if not kin.within_soft_limits(q_sol):
                    continue
                links = kin.fk_links(q_sol)
                com_r = com_eval.evaluate(
                    com_eval.compute_com(dog_m, dog_mp, T_link0, links),
                    pose, poly, phase='work',
                )
                if not com_r['ok']:
                    continue
                if not aud.fast_esdf_prefilter(T_link0, T_base_inv, links):
                    continue
                sv_v = kin.linear_jacobian_sv_min(q_sol)
                if sv_v < min_sv:
                    continue

                can_extend = False
                step_val = 0.0
                q_adj = q_sol
                if bid in active:
                    q_prev = active[bid]['ql'][-1]
                    q_adj = q_sol.copy()
                    for j in range(6):
                        diff = q_adj[j] - q_prev[j]
                        if diff > math.pi and (q_adj[j] - 2.0 * math.pi) >= kin.q_lo[j]:
                            q_adj[j] -= 2.0 * math.pi
                        elif diff < -math.pi and (q_adj[j] + 2.0 * math.pi) <= kin.q_hi[j]:
                            q_adj[j] += 2.0 * math.pi
                    step_val = float(np.max(np.abs(q_adj - q_prev)))
                    if step_val <= max_step:
                        can_extend = True

                rep = aud.audit_pose(
                    T_link0, T_base, q_adj,
                    check_fov=False, standoff_m=standoff_m, is_scan=is_scan,
                    early_stop_mm=min_clr_mm, use_esdf_skip=True,
                )
                if rep['collision'] or rep['min_clearance_mm'] < min_clr_mm:
                    continue

                if can_extend and step_val > mid_step:
                    q_mid = 0.5 * (q_adj + active[bid]['ql'][-1])
                    rep_m = aud.audit_pose(
                        T_link0, T_base, q_mid,
                        check_fov=False, standoff_m=standoff_m, is_scan=is_scan,
                        early_stop_mm=min_clr_mm, use_esdf_skip=True,
                    )
                    if rep_m['collision'] or rep_m['min_clearance_mm'] < min_clr_mm:
                        can_extend = False

                if can_extend:
                    rec = active[bid]
                    next_active[bid] = {
                        'idxl': rec['idxl'] + [pt_idx],
                        'ql': rec['ql'] + [q_adj],
                        'clrs': rec['clrs'] + [float(rep['min_clearance_mm'])],
                        'fovs': rec['fovs'] + [bool(fov_ok)],
                        'tips': rec['tips'] + [float(com_r['tip_angle_deg'])],
                    }
                else:
                    if bid in active:
                        flush_bid(bid, active[bid])
                    next_active[bid] = {
                        'idxl': [pt_idx],
                        'ql': [q_adj],
                        'clrs': [float(rep['min_clearance_mm'])],
                        'fovs': [bool(fov_ok)],
                        'tips': [float(com_r['tip_angle_deg'])],
                    }

            for bk, rec in active.items():
                if bk not in next_active:
                    flush_bid(bk, rec)
            active = next_active

        for bk, rec in active.items():
            flush_bid(bk, rec)

        best_for_pose = None
        for bk, rec in finished:
            idxl = rec['idxl']
            seg_len = indices_length(P, idxl)
            is_full_seam = (len(idxl) == seam['total_pts'])
            if seg_len < min_seg_len and not (allow_short_full and is_full_seam):
                continue
            fov_rate = sum(1 for v in rec['fovs'] if v) / max(1, len(rec['fovs']))
            score = (
                len(idxl) * 100.0
                + seg_len * 150.0
                + front_bonus * 6.0
                + fov_rate * 8.0
                + min(min(rec['clrs']), 30.0) * 0.25
                + min(min(rec['tips']), 45.0) * 0.12
                - tilt_penalty
            )
            if best_for_pose is None or score > best_for_pose[0]:
                best_for_pose = (score, {
                    'branch_id': int(bk),
                    'roll_deg': r_f,
                    'work_angle_deg': wa_f,
                    'travel_angle_deg': tr_f,
                    'pt_indices': idxl,
                    'qs': [q.tolist() for q in rec['ql']],
                    'min_clr_mm': round(float(min(rec['clrs'])), 3),
                    'min_tip_deg': round(float(min(rec['tips'])), 2),
                    'fov_rate': float(fov_rate),
                })
        if best_for_pose is not None:
            candidates_found.append(best_for_pose)
    return candidates_found


def _find_best_pass_runs(
    si: int,
    seam: Dict[str, Any],
    chunk: List[int],
    is_scan: bool,
    frame_cache: Dict[Tuple[int, int, float, float], np.ndarray],
    fov_cache: Optional[Dict[Tuple[int, int, float, float], bool]],
    fov_hard: bool,
    standoff_m: float,
    T_base: np.ndarray,
    T_link0: np.ndarray,
    T_l0_inv: np.ndarray,
    T_base_inv: np.ndarray,
    pose: Sequence[float],
    poly: Tuple[float, float],
    dog_m: float,
    dog_mp: np.ndarray,
    kin: Zu7Kinematics,
    torch_g: BentTorchSensorModel,
    com_eval: WholeBodyCoM,
    aud: ComponentCollisionAuditor,
    min_clr_mm: float,
    min_sv: float,
    enable_tier2: bool = True,
) -> List[Dict[str, Any]]:
    """两级自适应姿态搜索：Tier-1 常规姿态极速求解；若未覆盖整段外露缝，按需触发 Tier-2 精细避障姿态。"""
    proc = seam['proc']
    base_tr = float(proc.get('travel_angle_deg', 0.0))
    rolls = [float(r) for r in proc['roll_deg_candidates']]
    work_angs = [float(w) for w in proc['work_angle_deg_candidates']]

    # Tier-1：常规 6 滚转角 × 3 工作倾角（全命中预计算缓存）
    tier1_triples = [(r, wa, base_tr) for r in rolls for wa in work_angs]
    candidates_found = _search_orientation_runs(
        si, seam, chunk, tier1_triples, is_scan, frame_cache, fov_cache, fov_hard, standoff_m,
        T_base, T_link0, T_l0_inv, T_base_inv, pose, poly, dog_m, dog_mp,
        kin, torch_g, com_eval, aud, min_clr_mm, min_sv,
    )
    best_cov = max((len(c[1]['pt_indices']) for c in candidates_found), default=0)

    # 仅对距离肩部有效工作包络内（或 Tier-1 已有部分命中）的近侧焊段触发 Tier-2，避免对远端超臂展缝空转
    p_sh = T_link0[:3, 3] + T_link0[:3, 2] * kin.D1
    near_for_tier2 = (best_cov > 0) or (
        float(np.min(np.linalg.norm(seam['P_map'][chunk] - p_sh[None, :], axis=1))) <= 0.92
    )

    # Tier-2a：当 Tier-1 未完整覆盖本外露段时，补充大工作倾角 (±20°) 与 30° 步进精细滚转角
    if enable_tier2 and near_for_tier2 and best_cov < len(chunk):
        wa_fine = [float(w) for w in proc.get('work_angle_deg_fine_candidates', [])]
        r_fine = [float(r) for r in proc.get('roll_deg_fine_candidates', [])]
        wa_core = [0.0] if 0.0 in work_angs else work_angs[:1]
        tier2a_triples: List[Tuple[float, float, float]] = []
        for r in rolls:
            for wa in wa_fine:
                tier2a_triples.append((r, wa, base_tr))
        for r in r_fine:
            for wa in wa_core:
                tier2a_triples.append((r, wa, base_tr))
        if tier2a_triples:
            candidates_found.extend(_search_orientation_runs(
                si, seam, chunk, tier2a_triples, is_scan, frame_cache, fov_cache, fov_hard, standoff_m,
                T_base, T_link0, T_l0_inv, T_base_inv, pose, poly, dog_m, dog_mp,
                kin, torch_g, com_eval, aud, min_clr_mm, min_sv,
            ))
            best_cov = max((len(c[1]['pt_indices']) for c in candidates_found), default=0)

    # Tier-2b：仍未覆盖满段时，在工艺许可范围内尝试推/拉行走倾角 (±8°) 绕开肋板/拐角干涉
    if enable_tier2 and near_for_tier2 and best_cov < len(chunk):
        tr_fine = [float(t) for t in proc.get('travel_angle_deg_fine_candidates', [])]
        if tr_fine:
            wa_core = [0.0] if 0.0 in work_angs else work_angs[:1]
            tier2b_triples = [(r, wa, tr) for tr in tr_fine for r in rolls for wa in wa_core]
            candidates_found.extend(_search_orientation_runs(
                si, seam, chunk, tier2b_triples, is_scan, frame_cache, fov_cache, fov_hard, standoff_m,
                T_base, T_link0, T_l0_inv, T_base_inv, pose, poly, dog_m, dog_mp,
                kin, torch_g, com_eval, aud, min_clr_mm, min_sv,
            ))

    candidates_found.sort(key=lambda x: x[0], reverse=True)
    return [item[1] for item in candidates_found[:6]]


def _find_azimuth_pass_runs(
    seam: Dict[str, Any],
    chunk: List[int],
    wp_yaw: float,
    T_base: np.ndarray,
    T_link0: np.ndarray,
    T_l0_inv: np.ndarray,
    T_base_inv: np.ndarray,
    pose: Sequence[float],
    poly: Tuple[float, float],
    dog_m: float,
    dog_mp: np.ndarray,
    kin: Zu7Kinematics,
    torch_g: BentTorchSensorModel,
    com_eval: WholeBodyCoM,
    aud: ComponentCollisionAuditor,
    min_clr_mm: float,
    min_sv: float,
) -> List[Dict[str, Any]]:
    """恒定工件方位角稳姿搜索（专攻 U 形/弧形/拐角焊缝，彻底消除沿切向滚转 180° 导致的碰壁）。

    所有方位角 az_map_rad = wp_yaw + az_local 严格绑定工件旋转 OBB 主轴，保持 100% 旋转不变性；
    若某焊缝工艺显式锁定了 roll_angle_range_deg，则自动跳过本模式以尊重工艺约束。
    """
    proc = seam['proc']
    if proc.get('roll_angle_range_deg') is not None:
        return []
    P, A_arr = seam['P_map'], seam['A_map']
    max_step = float(proc['max_joint_step_rad'])
    mid_step = float(proc['midpoint_fcl_step_rad'])
    min_seg_len = float(proc['min_segment_length_m'])
    allow_short_full = bool(proc['allow_short_full_seam'])
    stickout = float(proc['wire_stickout_m'])

    wa_lo, wa_hi = [float(v) for v in proc.get('work_angle_range_deg', [-25.0, 25.0])]
    tilts = [float(t) for t in (0.0, 12.0, -12.0, 20.0, -20.0) if wa_lo - 1e-6 <= t <= wa_hi + 1e-6]
    if not tilts:
        tilts = [0.0]

    candidates_found: List[Tuple[float, Dict[str, Any]]] = []
    for az_local_deg in (0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0, 270.0, 300.0, 330.0):
        az_map_rad = float(wp_yaw) + math.radians(az_local_deg)
        for tx_deg in tilts:
            tx_rad = math.radians(tx_deg)
            active: Dict[int, Dict[str, Any]] = {}
            finished: List[Tuple[int, Dict[str, Any]]] = []

            def flush_bid(bk: int, rec: Dict[str, Any]) -> None:
                if len(rec['idxl']) >= 2:
                    finished.append((bk, rec))

            for pt_idx in chunk:
                F_tgt, _ = build_azimuth_process_frame(
                    P[pt_idx], A_arr[pt_idx], az_map_rad, tx_rad, 0.0, z_back_offset_m=stickout,
                )
                sols = torch_g.solve_ik_for_tcp(T_l0_inv @ F_tgt)
                if not sols:
                    for bk, rec in list(active.items()):
                        flush_bid(bk, rec)
                    active = {}
                    continue

                next_active: Dict[int, Dict[str, Any]] = {}
                for q_sol, bid in sols:
                    if not kin.within_soft_limits(q_sol):
                        continue
                    links = kin.fk_links(q_sol)
                    com_r = com_eval.evaluate(
                        com_eval.compute_com(dog_m, dog_mp, T_link0, links),
                        pose, poly, phase='work',
                    )
                    if not com_r['ok']:
                        continue
                    if not aud.fast_esdf_prefilter(T_link0, T_base_inv, links):
                        continue
                    sv_v = kin.linear_jacobian_sv_min(q_sol)
                    if sv_v < min_sv:
                        continue

                    can_extend = False
                    step_val = 0.0
                    q_adj = q_sol
                    if bid in active:
                        q_prev = active[bid]['ql'][-1]
                        q_adj = q_sol.copy()
                        for j in range(6):
                            diff = q_adj[j] - q_prev[j]
                            if diff > math.pi and (q_adj[j] - 2.0 * math.pi) >= kin.q_lo[j]:
                                q_adj[j] -= 2.0 * math.pi
                            elif diff < -math.pi and (q_adj[j] + 2.0 * math.pi) <= kin.q_hi[j]:
                                q_adj[j] += 2.0 * math.pi
                        step_val = float(np.max(np.abs(q_adj - q_prev)))
                        if step_val <= max_step:
                            can_extend = True

                    rep = aud.audit_pose(
                        T_link0, T_base, q_adj,
                        check_fov=False, is_scan=False,
                        early_stop_mm=min_clr_mm, use_esdf_skip=True,
                    )
                    if rep['collision'] or rep['min_clearance_mm'] < min_clr_mm:
                        continue

                    if can_extend and step_val > mid_step:
                        q_mid = 0.5 * (q_adj + active[bid]['ql'][-1])
                        rep_m = aud.audit_pose(
                            T_link0, T_base, q_mid,
                            check_fov=False, is_scan=False,
                            early_stop_mm=min_clr_mm, use_esdf_skip=True,
                        )
                        if rep_m['collision'] or rep_m['min_clearance_mm'] < min_clr_mm:
                            can_extend = False

                    if can_extend:
                        rec = active[bid]
                        next_active[bid] = {
                            'idxl': rec['idxl'] + [pt_idx],
                            'ql': rec['ql'] + [q_adj],
                            'clrs': rec['clrs'] + [float(rep['min_clearance_mm'])],
                            'tips': rec['tips'] + [float(com_r['tip_angle_deg'])],
                        }
                    else:
                        if bid in active:
                            flush_bid(bid, active[bid])
                        next_active[bid] = {
                            'idxl': [pt_idx],
                            'ql': [q_adj],
                            'clrs': [float(rep['min_clearance_mm'])],
                            'tips': [float(com_r['tip_angle_deg'])],
                        }

                for bk, rec in active.items():
                    if bk not in next_active:
                        flush_bid(bk, rec)
                active = next_active

            for bk, rec in active.items():
                flush_bid(bk, rec)

            best_for_az = None
            for bk, rec in finished:
                idxl = rec['idxl']
                seg_len = indices_length(P, idxl)
                is_full_seam = (len(idxl) == seam['total_pts'])
                if seg_len < min_seg_len and not (allow_short_full and is_full_seam):
                    continue
                score = (
                    len(idxl) * 100.0
                    + seg_len * 150.0
                    + min(min(rec['clrs']), 30.0) * 0.25
                    + min(min(rec['tips']), 45.0) * 0.12
                    - 0.15 * abs(tx_deg)
                )
                if best_for_az is None or score > best_for_az[0]:
                    best_for_az = (score, {
                        'branch_id': int(bk),
                        'orient_mode': 'azimuth',
                        'az_map_rad': az_map_rad,
                        'roll_deg': float(az_local_deg),
                        'work_angle_deg': float(tx_deg),
                        'travel_angle_deg': 0.0,
                        'pt_indices': idxl,
                        'qs': [q.tolist() for q in rec['ql']],
                        'min_clr_mm': round(float(min(rec['clrs'])), 3),
                        'min_tip_deg': round(float(min(rec['tips'])), 2),
                    })
            if best_for_az is not None:
                candidates_found.append(best_for_az)
                # 若已以零倾角完整覆盖整段且间隙充足，可提前收束以加速
                if len(best_for_az[1]['pt_indices']) == len(chunk) and abs(tx_deg) < 1e-6 and best_for_az[1]['min_clr_mm'] >= max(min_clr_mm + 2.0, 6.0):
                    break

    candidates_found.sort(key=lambda x: x[0], reverse=True)
    return [item[1] for item in candidates_found[:6]]


def _generate_rescue_candidates_for_seams(
    wid: str,
    cfg: Dict[str, Any],
    all_wp_entries: Sequence[Dict[str, Any]],
    target_seams: Sequence[Dict[str, Any]],
    existing_poses: Sequence[Sequence[float]],
) -> List[Tuple[Tuple[float, float, float], str]]:
    """Stage B2 局部救援候选：仅针对 Stage B1 之后仍未覆盖的外露焊缝，在其最近工件边补充细密站位。"""
    we = cfg['_wp_derived'][wid]
    cx, cy, wp_yaw, hl, hw = we['wp_obb']
    c_wp, s_wp = math.cos(wp_yaw), math.sin(wp_yaw)
    stances = list(cfg['stability']['enabled_stances'])
    arm_xyz = cfg['robot']['dog_to_arm_xyz_m']
    deck_z = float(cfg['robot']['deck_top_z_m'])
    env_obbs = extract_env_obbs_2d(cfg)

    def _wrap_pi(ang: float) -> float:
        return float((ang + math.pi) % (2.0 * math.pi) - math.pi)

    off_center_arm = math.hypot(float(arm_xyz[0]), float(arm_xyz[1])) > 0.025
    stance_dists: List[Tuple[str, List[float]]] = []
    if 'kneel' in stances:
        stance_dists.append(('kneel', [0.28, 0.36, 0.52]))
    for alt_s in ('crouch_lean', 'crouch', 'lean_fwd', 'stand'):
        if alt_s in stances:
            stance_dists.append((alt_s, [0.28, 0.38, 0.52]))
            break

    local_cands: List[Tuple[Tuple[float, float, float], Tuple[float, float, float], str]] = []

    def add_loc(lx: float, ly: float, lyaw: float, mode: str) -> None:
        lyaw_w = _wrap_pi(lyaw)
        mx = cx + float(lx) * c_wp - float(ly) * s_wp
        my = cy + float(lx) * s_wp + float(ly) * c_wp
        myaw = _wrap_pi(wp_yaw + lyaw_w)
        if any(math.hypot(mx - ep[0], my - ep[1]) < 0.12 and abs(_wrap_pi(myaw - ep[2])) < 0.25 for ep in existing_poses):
            return
        if dog_pose_valid((mx, my, myaw), mode, all_wp_entries, arm_xyz, deck_z, extra_pad=0.02, arm_pad=0.10, env_boxes=env_obbs):
            local_cands.append(((round(float(lx), 5), round(float(ly), 5), round(lyaw_w, 5)), (round(mx, 5), round(my, 5), round(myaw, 5)), mode))

    for seam in target_seams:
        P_map = seam['P_map']
        exp_idx = [i for i, ok in enumerate(seam['exposed']) if ok]
        if len(exp_idx) < 2:
            continue
        anchors = [exp_idx[0], exp_idx[len(exp_idx) // 2], exp_idx[-1]]
        for ai in anchors:
            dx = float(P_map[ai][0]) - cx
            dy = float(P_map[ai][1]) - cy
            tx = max(-hl, min(hl, dx * c_wp + dy * s_wp))
            ty = max(-hw, min(hw, -dx * s_wp + dy * c_wp))
            edge_dists = sorted([
                (abs(ty + hw), 'bottom'),
                (abs(hw - ty), 'top'),
                (abs(tx + hl), 'left'),
                (abs(hl - tx), 'right'),
            ], key=lambda e: e[0])
            for _, edge_name in edge_dists[:2]:
                for mode, tdists in stance_dists:
                    for d in tdists:
                        for shift in (-0.18, 0.0, 0.18):
                            if edge_name == 'bottom':
                                lx = max(-hl - 0.12, min(hl + 0.12, tx + shift))
                                add_loc(lx, -(hw + d), +0.5 * math.pi, mode)
                                add_loc(lx, -(hw + d), 0.0, mode)
                                if off_center_arm:
                                    add_loc(lx, -(hw + d), math.pi, mode)
                            elif edge_name == 'top':
                                lx = max(-hl - 0.12, min(hl + 0.12, tx + shift))
                                add_loc(lx, +(hw + d), -0.5 * math.pi, mode)
                                add_loc(lx, +(hw + d), 0.0, mode)
                                if off_center_arm:
                                    add_loc(lx, +(hw + d), math.pi, mode)
                            elif edge_name == 'left':
                                ly = max(-hw - 0.12, min(hw + 0.12, ty + shift))
                                add_loc(-(hl + d), ly, 0.0, mode)
                                add_loc(-(hl + d), ly, +0.5 * math.pi, mode)
                                if off_center_arm:
                                    add_loc(-(hl + d), ly, -0.5 * math.pi, mode)
                            else:
                                ly = max(-hw - 0.12, min(hw + 0.12, ty + shift))
                                add_loc(+(hl + d), ly, math.pi, mode)
                                add_loc(+(hl + d), ly, +0.5 * math.pi, mode)
                                if off_center_arm:
                                    add_loc(+(hl + d), ly, -0.5 * math.pi, mode)

    # 在工件 OBB 局部系严格旋转不变去重
    kept_local: List[Tuple[Tuple[float, float, float], str]] = []
    uniq_map: List[Tuple[Tuple[float, float, float], str]] = []
    for lp, mp_pose, m in local_cands:
        if any(um == m and math.hypot(lp[0] - ulp[0], lp[1] - ulp[1]) < 0.10 and abs(_wrap_pi(lp[2] - ulp[2])) < 0.22 for ulp, um in kept_local):
            continue
        kept_local.append((lp, m))
        uniq_map.append((mp_pose, m))
    return uniq_map[:32]


def _eval_candidate_station(cand: Tuple[Tuple[float, float, float], str]) -> Optional[Dict[str, Any]]:
    """评估单个候选 (pose_map, stance)：校验到站收臂无碰 + 求解全部连续无碰焊接焊段。"""
    pose, mode = cand
    cfg = _W_CTX['cfg']
    kin: Zu7Kinematics = _W_CTX['kin']
    torch_g: BentTorchSensorModel = _W_CTX['torch_g']
    com_eval: WholeBodyCoM = _W_CTX['com_eval']
    aud: ComponentCollisionAuditor = _W_CTX['aud']
    seams = _W_CTX['seams']
    weld_frames = _W_CTX['weld_frame_cache']
    standoff_m = _W_CTX['standoff_m']

    arm_xyz = cfg['robot']['dog_to_arm_xyz_m']
    arm_rpy = cfg['robot']['dog_to_arm_rpy_rad']
    base_off = cfg['arm_model']['kinematics'].get('base_offset_m', [0.0, 0.0, 0.0])
    min_clr_mm = float(cfg['collision']['min_fcl_clearance_mm'])
    min_sv = float(cfg['arm_model']['min_singularity_sv'])
    q_home = np.radians(np.asarray(cfg['robot']['home_q_deg'], dtype=np.float64))
    reach_max = float(cfg['arm_model']['nominal_reach_m']) + torch_g.tcp_offset_norm_m + 0.08

    T_base, T_link0, T_l0_inv, T_base_inv, _, legs, poly = make_station_transforms(
        pose, mode, arm_xyz, arm_rpy, base_off,
    )
    # 关键门禁：到站瞬间折叠收臂姿态 home_q 必须相对工件/障碍/机身零碰撞，保证安全进出站
    rep_home = aud.audit_pose(
        T_link0, T_base, q_home,
        check_fov=False, is_scan=True,
        early_stop_mm=min_clr_mm, use_esdf_skip=False,
    )
    if rep_home['collision'] or rep_home['min_clearance_mm'] < min_clr_mm:
        return None

    dog_m, dog_mp = com_eval.precompute_dog(T_base, legs)
    p_shoulder = T_link0[:3, 3] + T_link0[:3, 2] * kin.D1

    runs: List[Dict[str, Any]] = []
    for si, seam in enumerate(seams):
        proc = seam['proc']
        if not proc.get('enabled', True):
            continue
        chunks = seam['chunks']
        if not chunks:
            continue
        P = seam['P_map']

        for chunk in chunks:
            if len(chunk) < 2:
                continue
            if float(np.min(np.linalg.norm(P[chunk] - p_shoulder[None, :], axis=1))) > reach_max:
                continue

            # 两级自适应连续无碰焊接姿态搜索（常规姿态未满段时自动启用二级精细避障角）
            enable_tier2 = bool(_W_CTX.get('enable_tier2', True))
            weld_cands = _find_best_pass_runs(
                si, seam, chunk, False, weld_frames, None, False, standoff_m,
                T_base, T_link0, T_l0_inv, T_base_inv, pose, poly, dog_m, dog_mp,
                kin, torch_g, com_eval, aud, min_clr_mm, min_sv,
                enable_tier2=enable_tier2,
            )
            if not weld_cands:
                continue

            def _pack_run(wc_item: Dict[str, Any], pool_cands: List[Dict[str, Any]]) -> Dict[str, Any]:
                sub_pts = wc_item['pt_indices']
                sub_set = set(sub_pts)
                alt_o = [
                    (alt['roll_deg'], alt['work_angle_deg'], alt['travel_angle_deg'])
                    for alt in pool_cands
                    if alt is not wc_item and sub_set.issubset(set(alt['pt_indices']))
                ]
                return {
                    'seam_idx': si,
                    'seam_id': seam['id'],
                    'pt_indices': sub_pts,
                    'seg_len_m': float(indices_length(P, sub_pts)),
                    'roll_deg': wc_item['roll_deg'],
                    'work_angle_deg': wc_item['work_angle_deg'],
                    'travel_angle_deg': wc_item['travel_angle_deg'],
                    'alt_weld_orients': alt_o,
                    'wire_stickout_m': float(proc['wire_stickout_m']),
                    'weld_qs': wc_item['qs'],
                }

            wc0 = weld_cands[0]
            runs.append(_pack_run(wc0, weld_cands))
            # 互补多段拼接：若主姿态未覆满整段外露缝，且存在另一姿态可额外覆住 >= 2 个未覆盖点，则同站保留双段接续
            if len(wc0['pt_indices']) < len(chunk) and len(weld_cands) > 1:
                cov0 = set(wc0['pt_indices'])
                comp = max(
                    weld_cands[1:],
                    key=lambda c: (len(set(c['pt_indices']) - cov0), len(c['pt_indices'])),
                )
                if len(set(comp['pt_indices']) - cov0) >= 2:
                    runs.append(_pack_run(comp, weld_cands))

    if not runs:
        return None
    return {'pose_map': list(pose), 'stance': mode, 'runs': runs}


def _trim_run_to_uncovered(
    run: Dict[str, Any],
    seam: Dict[str, Any],
    covered_set: set,
    min_seg_len: float,
    min_split_len: float,
    overlap_len: float,
    allow_short_full: bool,
) -> Optional[Tuple[List[int], List[int], float, bool]]:
    """从候选焊段中裁出尚未被覆盖的连续有效子段，并在跨站接续处保留搭接量 overlap_len。"""
    idxl = run['pt_indices']
    P = seam['P_map']
    new_pos = [k for k, pi in enumerate(idxl) if pi not in covered_set]
    if not new_pos:
        return None

    # 切分为连续未覆盖位置区间，取新增覆盖点数最多（平手取最长）的片段
    blocks: List[Tuple[int, int]] = []
    s0 = new_pos[0]
    p_prev = new_pos[0]
    for pos in new_pos[1:]:
        if pos == p_prev + 1:
            p_prev = pos
        else:
            blocks.append((s0, p_prev))
            s0 = p_prev = pos
    blocks.append((s0, p_prev))

    best_blk = max(blocks, key=lambda b: (b[1] - b[0] + 1, indices_length(P, idxl[b[0]:b[1] + 1])))
    b0, b1 = best_blk
    is_split = bool(covered_set) or (b0 > 0) or (b1 < len(idxl) - 1) or (len(idxl) < seam['exposed_pts'])

    # 跨站接续时在接缝端向前/向后延伸搭接量 overlap_len
    actual_overlap = 0.0
    if overlap_len > 1e-4:
        acc = 0.0
        while b0 > 0 and acc < overlap_len:
            step_d = float(np.linalg.norm(P[idxl[b0]] - P[idxl[b0 - 1]]))
            b0 -= 1
            acc += step_d
        actual_overlap += acc
        acc2 = 0.0
        while b1 < len(idxl) - 1 and acc2 < overlap_len:
            step_d = float(np.linalg.norm(P[idxl[b1 + 1]] - P[idxl[b1]]))
            b1 += 1
            acc2 += step_d
        actual_overlap += acc2

    sub_idxl = idxl[b0:b1 + 1]
    if len(sub_idxl) < 2:
        return None
    sub_len = indices_length(P, sub_idxl)
    is_full = (len(sub_idxl) == seam['total_pts'])
    req_min = min_split_len if is_split else min_seg_len
    if sub_len < req_min and not (allow_short_full and is_full):
        return None
    new_pts = [pi for pi in sub_idxl if pi not in covered_set]
    if not new_pts:
        return None
    return sub_idxl, new_pts, round(actual_overlap, 4), is_split


def _diagnose_uncovered_7reasons(
    wid: str,
    cfg: Dict[str, Any],
    seams: List[Dict[str, Any]],
    cands: List[Tuple[Tuple[float, float, float], str]],
    covered_by_seam: Dict[int, set],
    kin: Zu7Kinematics,
    torch_g: BentTorchSensorModel,
    com_eval: WholeBodyCoM,
    aud: ComponentCollisionAuditor,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """对每条焊缝的未覆盖点进行 7 类独立原因归因，并输出逐缝审计列表与汇总统计。"""
    arm_xyz = cfg['robot']['dog_to_arm_xyz_m']
    arm_rpy = cfg['robot']['dog_to_arm_rpy_rad']
    base_off = cfg['arm_model']['kinematics'].get('base_offset_m', [0.0, 0.0, 0.0])
    min_clr_mm = float(cfg['collision']['min_fcl_clearance_mm'])
    min_sv = float(cfg['arm_model']['min_singularity_sv'])
    standoff_m = float(cfg['precision_scan']['scan_standoff_m'])
    fov_hard = bool(cfg['precision_scan']['fov_hard_constraint'])
    T_focus_sen = torch_g.T_scan_focus_sensor(standoff_m)
    reach_max = float(cfg['arm_model']['nominal_reach_m']) + torch_g.tcp_offset_norm_m + 0.08

    # 抽样代表性候选站位用于诊断（覆盖全周方位与启用站姿，保证速度与精度平衡）
    step_c = max(1, len(cands) // 72)
    diag_cands = cands[::step_c]
    st_cache = []
    for pose, mode in diag_cands:
        T_base, T_link0, T_l0_inv, T_base_inv, _, legs, poly = make_station_transforms(
            pose, mode, arm_xyz, arm_rpy, base_off,
        )
        dog_m, dog_mp = com_eval.precompute_dog(T_base, legs)
        p_sh = T_link0[:3, 3] + T_link0[:3, 2] * kin.D1
        st_cache.append((pose, T_base, T_link0, T_l0_inv, T_base_inv, poly, dog_m, dog_mp, p_sh))

    audit_list: List[Dict[str, Any]] = []
    reason_totals: Dict[str, Dict[str, Any]] = {
        r: {'seams': 0, 'len_m': 0.0, 'pts': 0, 'label_zh': UNREACHABLE_REASON_ZH[r]}
        for r in UNREACHABLE_REASON_ORDER
    }

    for si, seam in enumerate(seams):
        cov_set = covered_by_seam.get(si, set())
        P, T, A = seam['P_map'], seam['T_map'], seam['A_map']
        proc = seam['proc']
        stickout = float(proc['wire_stickout_m'])
        tr_rad = math.radians(float(proc.get('travel_angle_deg', 0.0)))
        rolls = proc['roll_deg_candidates']
        was = proc['work_angle_deg_candidates']
        edges = seam['edges']
        n = seam['total_pts']

        pt_reason: List[str] = ['none'] * n
        point_state_codes: List[int] = [0] * n
        any_weld_ok = bool(cov_set)
        any_scan_ok = bool(cov_set)

        for pi in range(n):
            if pi in cov_set:
                pt_reason[pi] = 'none'
                point_state_codes[pi] = 0
                continue
            if not seam['exposed'][pi]:
                pt_reason[pi] = 'placement_or_self_occluded'
                point_state_codes[pi] = 1
                continue

            # 独立分层诊断：区分 weld_ik / com_unstable / fcl_collision / process_or_min_seg
            has_weld_ik = False
            has_com = False
            has_fcl = False

            p_w = P[pi]
            near_sts = [sc for sc in st_cache if float(np.linalg.norm(p_w - sc[8])) <= reach_max]
            diag_rolls = [r for r in rolls if r in (0.0, 45.0, -45.0, 90.0, -90.0, 180.0)] or list(rolls[:4])
            diag_was = [was[0]] + ([was[1]] if len(was) > 1 else [])

            for r_deg in diag_rolls:
                if has_fcl:
                    break
                r_rad = math.radians(float(r_deg))
                for wa_deg in diag_was:
                    if has_fcl:
                        break
                    wa_rad = math.radians(float(wa_deg))
                    F_weld, _ = build_process_frame(p_w, T[pi], A[pi], r_rad, wa_rad, tr_rad, z_back_offset_m=stickout)

                    for pose, T_base, T_link0, T_l0_inv, T_base_inv, poly, dog_m, dog_mp, _ in near_sts:
                        sols_w = torch_g.solve_ik_for_tcp(T_l0_inv @ F_weld)
                        valid_w = [q for q, _ in sols_w if kin.within_soft_limits(q) and kin.linear_jacobian_sv_min(q) >= min_sv]
                        if not valid_w:
                            continue
                        has_weld_ik = True

                        com_w_list = [
                            q for q in valid_w
                            if com_eval.evaluate(com_eval.compute_com(dog_m, dog_mp, T_link0, kin.fk_links(q)), pose, poly, phase='work')['ok']
                        ]
                        if not com_w_list:
                            continue
                        has_com = True

                        w_fcl_ok = any(
                            aud.fast_esdf_prefilter(T_link0, T_base_inv, kin.fk_links(q))
                            and (not aud.audit_pose(T_link0, T_base, q, check_fov=False, is_scan=False, early_stop_mm=min_clr_mm, use_esdf_skip=False)['collision'])
                            for q in com_w_list[:2]
                        )
                        if not w_fcl_ok:
                            continue
                        has_fcl = True
                        break

            if has_weld_ik and has_com and has_fcl:
                any_weld_ok = True
                pt_reason[pi] = 'process_or_min_seg'
                point_state_codes[pi] = 3
            elif has_com:
                pt_reason[pi] = 'fcl_collision'
                point_state_codes[pi] = 3
            elif has_weld_ik:
                pt_reason[pi] = 'com_unstable'
                point_state_codes[pi] = 3
            else:
                pt_reason[pi] = 'weld_ik_or_reach_fail'
                point_state_codes[pi] = 3

        # 按边归因统计各原因覆盖长度与点数
        reason_pts: Dict[str, int] = {}
        reason_len: Dict[str, float] = {}
        for pi in range(n):
            r = pt_reason[pi]
            if r != 'none':
                reason_pts[r] = reason_pts.get(r, 0) + 1
                reason_totals[r]['pts'] += 1

        covered_len_m = 0.0
        for ei, elen in enumerate(edges):
            if (ei in cov_set) and ((ei + 1) in cov_set):
                covered_len_m += float(elen)
            else:
                r0, r1 = pt_reason[ei], pt_reason[ei + 1]
                r_edge = r0 if r0 != 'none' else r1
                if r_edge == 'none':
                    r_edge = 'process_or_min_seg'
                reason_len[r_edge] = reason_len.get(r_edge, 0.0) + float(elen)
                reason_totals[r_edge]['len_m'] += float(elen)

        cov_cnt = len(cov_set)
        if cov_cnt == n:
            status = 'covered'
            primary_r = 'none'
        elif cov_cnt > 0:
            status = 'partially_covered'
            primary_r = max(reason_pts.items(), key=lambda kv: (reason_len.get(kv[0], 0.0), kv[1]))[0] if reason_pts else 'process_or_min_seg'
        else:
            status = 'unreachable'
            primary_r = max(reason_pts.items(), key=lambda kv: (reason_len.get(kv[0], 0.0), kv[1]))[0] if reason_pts else 'placement_or_self_occluded'

        if primary_r != 'none':
            reason_totals[primary_r]['seams'] += 1

        audit_list.append({
            'workpiece_id': wid,
            'workpiece_frame': seam['workpiece_frame'],
            'seam_id': seam['id'],
            'weld_order': seam['weld_order'],
            'priority': seam['priority'],
            'total_pts': n,
            'exposed_pts': seam['exposed_pts'],
            'covered_pts': cov_cnt,
            'total_len_m': round(seam['total_len'], 5),
            'exposed_len_m': round(seam['exposed_len'], 5),
            'covered_len_m': round(covered_len_m, 5),
            'status': status,
            'weld_reachable': bool(any_weld_ok),
            'scan_reachable': bool(any_scan_ok),
            'assigned_station_ids': [],
            'assigned_task_ids': [],
            'primary_unreachable_reason': primary_r,
            'primary_unreachable_reason_zh': UNREACHABLE_REASON_ZH[primary_r],
            'reason_counts_pts': reason_pts,
            'reason_len_m': {k: round(v, 5) for k, v in reason_len.items()},
            'point_state_codes': point_state_codes,
            'pts_wp_m': [[round(float(c), 5) for c in p] for p in seam['P_wp']],
            'pts_map_m': [[round(float(c), 5) for c in p] for p in seam['P_map']],
        })

    for r in reason_totals:
        reason_totals[r]['len_m'] = round(reason_totals[r]['len_m'], 5)
    return audit_list, reason_totals


class DualReachabilityPlanner(WeldTrajectorySolverSlot):
    """三阶段离线规划求解器：阶段一机器狗站位 -> 阶段二每站 n 个采集点位 -> 阶段三焊接轨迹。"""

    def solve_weld_trajectory(self, *args, **kwargs) -> Optional[Dict[str, Any]]:
        """调用阶段三等弧长焊接轨迹规划器，返回 100% 精确 FCL 复核通过的焊接轨迹字典。"""
        ok, _, res = plan_segment_weld_trajectory(*args, **kwargs)
        return res if ok else None

    def evaluate_weld_reachability(
        self,
        weld_qs: Sequence[Sequence[float]],
        T_link0: np.ndarray,
        T_base: np.ndarray,
        pose_map: Sequence[float],
        poly: Tuple[float, float],
        dog_m: float,
        dog_mp: np.ndarray,
        roll_deg: float,
        wa_deg: float,
        travel_deg: float,
        kin: Zu7Kinematics,
        com_eval: WholeBodyCoM,
        aud: ComponentCollisionAuditor,
        min_clr_mm: float,
    ) -> Tuple[bool, Dict[str, Any]]:
        """对整段焊接参考关节角执行 100% 精确 FCL（use_esdf_skip=False）复核，仅返回结论与安全裕度。"""
        min_fcl = 1e9
        min_tip = 1e9
        min_mgn = 1e9
        min_lim = 1e9
        min_sv = 1e9
        for q_raw in weld_qs:
            q = np.asarray(q_raw, dtype=np.float64)
            if not kin.within_soft_limits(q):
                return False, {}
            lim_d = kin.min_limit_margin_deg(q)
            sv = kin.linear_jacobian_sv_min(q)
            links = kin.fk_links(q)
            com_r = com_eval.evaluate(com_eval.compute_com(dog_m, dog_mp, T_link0, links), pose_map, poly, phase='work')
            if not com_r['ok']:
                return False, {}
            rep = aud.audit_pose(
                T_link0, T_base, q,
                check_fov=False, is_scan=False,
                early_stop_mm=min_clr_mm, use_esdf_skip=False,
            )
            if rep['collision'] or rep['min_clearance_mm'] < min_clr_mm:
                return False, {}
            min_fcl = min(min_fcl, float(rep['min_clearance_mm']))
            min_tip = min(min_tip, float(com_r['tip_angle_deg']))
            min_mgn = min(min_mgn, float(com_r['d_margin_m']))
            min_lim = min(min_lim, float(lim_d))
            min_sv = min(min_sv, float(sv))

        return True, {
            'reachable': True,
            'min_fcl_clearance_mm': round(min_fcl, 3),
            'min_tip_angle_deg': round(min_tip, 2),
            'min_margin_m': round(min_mgn, 4),
            'min_limit_margin_deg': round(min_lim, 2),
            'min_singularity_sv': round(min_sv, 4),
            'roll_deg': round(float(roll_deg), 2),
            'work_angle_deg': round(float(wa_deg), 2),
            'travel_angle_deg': round(float(travel_deg), 2),
            'note': '仅含焊接可达性结论与安全裕度，不含实机焊接执行轨迹',
        }

    def plan_workpiece(
        self,
        wid: str,
        cfg: Dict[str, Any],
        seams_raw: Dict[str, Any],
        all_wp_entries: Sequence[Dict[str, Any]],
        quality: str = 'full_precision',
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> Dict[str, Any]:
        """完成单个工件的双重可达性选站、精配准 10 mm 扫描轨迹生成与 7 类归因诊断。"""
        t0 = time.time()
        we = cfg['_wp_derived'][wid]
        T_wp_map = we['T_wp_map']
        seams = prepare_workpiece_seams(wid, cfg, seams_raw)
        cands = generate_candidate_stations(wid, cfg, all_wp_entries, quality=quality, seams=seams)

        if progress_cb:
            progress_cb(0.05, f'{wid}: 评估 {len(cands)} 个旋转不变候选站位...')

        workers = min(int(cfg['planner'][quality].get('workers', 8)), os.cpu_count() or 4, max(1, len(cands)))
        valid_cands: List[Dict[str, Any]] = []
        if workers <= 1 or len(cands) <= 12:
            _init_worker(wid, cfg, seams, quality)
            for idx_c, cand in enumerate(cands):
                res = _eval_candidate_station(cand)
                if res is not None:
                    valid_cands.append(res)
                if progress_cb and idx_c % max(1, len(cands) // 10) == 0:
                    progress_cb(0.05 + 0.55 * (idx_c / max(1, len(cands))), f'{wid}: 候选评估 {idx_c}/{len(cands)}')
        else:
            # 必须使用 spawn 上下文：FastAPI/Qt 后台线程中若在 Linux 使用默认 fork() 会导致子进程死锁
            app_root = os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), '..'))
            cur_pp = os.environ.get('PYTHONPATH', '')
            if app_root not in cur_pp.split(os.pathsep):
                os.environ['PYTHONPATH'] = app_root + (os.pathsep + cur_pp if cur_pp else '')
            mp_ctx = mp.get_context('spawn')
            with mp_ctx.Pool(processes=workers, initializer=_init_worker, initargs=(wid, cfg, seams, quality)) as pool:
                done = 0
                for res in pool.imap_unordered(_eval_candidate_station, cands, chunksize=4):
                    done += 1
                    if res is not None:
                        valid_cands.append(res)
                    if progress_cb and done % max(1, len(cands) // 12) == 0:
                        progress_cb(0.05 + 0.55 * (done / max(1, len(cands))), f'{wid}: 候选评估 {done}/{len(cands)}')

        # 按工件 OBB 局部坐标确定性排序（消除多进程乱序，且保证旋转任意角度后贪心平手决策严格一致）
        cx_w, cy_w, yaw_w, _, _ = we['wp_obb']
        cw, sw = math.cos(yaw_w), math.sin(yaw_w)

        def _cand_local_sort_key(c: Dict[str, Any]) -> Tuple[str, float, float, float]:
            dx = float(c['pose_map'][0]) - cx_w
            dy = float(c['pose_map'][1]) - cy_w
            lx = dx * cw + dy * sw
            ly = -dx * sw + dy * cw
            lyaw = (float(c['pose_map'][2]) - yaw_w + math.pi) % (2.0 * math.pi) - math.pi
            return (c['stance'], round(lx, 4), round(ly, 4), round(lyaw, 4))

        valid_cands.sort(key=_cand_local_sort_key)

        if progress_cb:
            progress_cb(0.65, f'{wid}: 集合覆盖选站、阶段二 n 点采集与阶段三焊接轨迹合成...')

        # 主进程构建精确审查器与工件表面几何特征点云（用于阶段二高特征点位选取与阶段三精确焊轨）
        kin = Zu7Kinematics.from_config(cfg, limit_margin_deg=float(cfg['arm_model']['min_limit_margin_deg']) + 0.5)
        torch_g = BentTorchSensorModel(cfg, kin)
        com_eval = WholeBodyCoM(cfg, torch_g.payload_mass_kg, torch_g.payload_centroid_m)
        aud = ComponentCollisionAuditor(wid, cfg, kin, torch_g, build_esdf=True)
        surf_n = int(cfg.get('registration_capture', {}).get('surface_sample_count', 1000))
        surface_features = extract_workpiece_surface_features(aud.mesh_map, n_samples=surf_n, seed=42)

        arm_xyz = cfg['robot']['dog_to_arm_xyz_m']
        arm_rpy = cfg['robot']['dog_to_arm_rpy_rad']
        base_off = cfg['arm_model']['kinematics'].get('base_offset_m', [0.0, 0.0, 0.0])
        stance_bonus_map = cfg['stability'].get('stance_preference_bonus', {})

        covered_by_seam: Dict[int, set] = {i: set() for i in range(len(seams))}
        seg_counter_by_seam: Dict[int, int] = {i: 0 for i in range(len(seams))}
        used_cand_idxs: set = set()
        selected_stations: List[Dict[str, Any]] = []

        # 贪心集合覆盖选站 + 惰性实测重排（剔除零退刀死锁焊段后若弱于次优站则自动让位）+ 阶段二采集 + 阶段三焊轨
        while True:
            best_choice = None
            second_best_score = -1e18
            for ci, cand in enumerate(valid_cands):
                if ci in used_cand_idxs:
                    continue
                gain_pts = 0
                gain_len = 0.0
                prio_bonus = 0.0
                trimmed_runs = []
                # 同站内支持同一焊缝由双姿态互补拼接，用站内局部覆盖副本避免重复计分与重复焊段
                local_cov_by_seam: Dict[int, set] = {}
                for run in cand['runs']:
                    si = run['seam_idx']
                    seam = seams[si]
                    proc = seam['proc']
                    cur_cov = local_cov_by_seam.setdefault(si, set(covered_by_seam[si]))
                    tr = _trim_run_to_uncovered(
                        run, seam, cur_cov,
                        float(proc['min_segment_length_m']),
                        float(proc['min_split_segment_length_m']),
                        float(proc['overlap_length_m']),
                        bool(proc['allow_short_full_seam']),
                    )
                    if tr is None:
                        continue
                    sub_idxl, new_pts, ov_len, is_split = tr
                    cur_cov.update(sub_idxl)
                    gain_pts += len(new_pts)
                    gain_len += indices_length(seam['P_map'], sub_idxl)
                    prio_bonus += 1.0 / (1.0 + 0.05 * seam['weld_order'])
                    trimmed_runs.append((run, sub_idxl, new_pts, ov_len, is_split))
                if gain_pts == 0:
                    continue
                st_bonus = float(stance_bonus_map.get(cand['stance'], 0.0))
                arm_side_bonus = 0.0
                arm_r_xy = math.hypot(float(arm_xyz[0]), float(arm_xyz[1]))
                if arm_r_xy > 0.025:
                    # 偏心装臂时：优先机械臂基座所在外缘贴近工件侧，避免跨狗背远探
                    dyaw_c = float(cand['pose_map'][2])
                    ax_w = math.cos(dyaw_c) * float(arm_xyz[0]) - math.sin(dyaw_c) * float(arm_xyz[1])
                    ay_w = math.sin(dyaw_c) * float(arm_xyz[0]) + math.cos(dyaw_c) * float(arm_xyz[1])
                    u_to_wp = -outward_dir(cand['pose_map'], [we['wp_obb']])
                    arm_side_bonus = 1.2 * float((ax_w * u_to_wp[0] + ay_w * u_to_wp[1]) / arm_r_xy)
                score = gain_pts * 10.0 + gain_len * 20.0 + prio_bonus + st_bonus * 5.0 + arm_side_bonus
                if best_choice is None or score > best_choice[0]:
                    if best_choice is not None:
                        second_best_score = max(second_best_score, best_choice[0])
                    best_choice = (score, ci, cand, trimmed_runs, st_bonus, arm_side_bonus)
                else:
                    second_best_score = max(second_best_score, score)

            if best_choice is None:
                break

            _, ci, cand, trimmed_runs, st_bonus, arm_side_bonus = best_choice
            used_cand_idxs.add(ci)

            pose_map = cand['pose_map']
            mode = cand['stance']
            T_base, T_link0, T_l0_inv, _, _, legs, poly = make_station_transforms(
                pose_map, mode, arm_xyz, arm_rpy, base_off,
            )
            dog_m, dog_mp = com_eval.precompute_dog(T_base, legs)

            # 1. 阶段三：为本站全部负责焊段生成 100% 精确 FCL 复核通过（且含 >=15mm 真实退刀空间）的等弧长焊接轨迹
            verified_weld_tasks = []
            station_seam_pts: List[np.ndarray] = []
            pending_updates: List[Tuple[int, List[int]]] = []
            failed_run_ids = set()
            real_gain_pts = 0
            real_gain_len = 0.0
            real_prio_bonus = 0.0
            for run, sub_idxl, new_pts, ov_len, is_split in trimmed_runs:
                si = run['seam_idx']
                seam = seams[si]
                stickout = float(run.get('wire_stickout_m', seam['proc']['wire_stickout_m']))
                base_tr = float(run.get('travel_angle_deg', 0.0))
                weld_orients: List[Tuple[float, float, float]] = [(run['roll_deg'], run['work_angle_deg'], base_tr)]
                for alt_o in run.get('alt_weld_orients', []):
                    triple = (float(alt_o[0]), float(alt_o[1]), float(alt_o[2]) if len(alt_o) >= 3 else base_tr)
                    if triple not in weld_orients:
                        weld_orients.append(triple)

                w_ok, weld_res = False, None
                for wr_deg, wwa_deg, wtr_deg in weld_orients:
                    w_ok, _, weld_res = plan_segment_weld_trajectory(
                        seam['P_map'], seam['T_map'], seam['A_map'], sub_idxl,
                        wr_deg, wwa_deg, wtr_deg, stickout,
                        pose_map, T_base, T_link0, T_l0_inv, T_wp_map, poly, dog_m, dog_mp,
                        cfg, kin, torch_g, com_eval, aud,
                    )
                    if w_ok and weld_res is not None:
                        break
                if not w_ok or weld_res is None:
                    failed_run_ids.add(id(run))
                    continue

                real_gain_pts += len(new_pts)
                real_gain_len += indices_length(seam['P_map'], sub_idxl)
                real_prio_bonus += 1.0 / (1.0 + 0.05 * seam['weld_order'])
                station_seam_pts.append(seam['P_map'][sub_idxl])
                pending_updates.append((si, sub_idxl))
                verified_weld_tasks.append({
                    'seam_idx': si,
                    'seam_id': seam['id'],
                    'workpiece_id': wid,
                    'workpiece_frame': we['frame_id'],
                    'weld_order': seam['weld_order'],
                    'priority': seam['priority'],
                    'is_segmented': bool(is_split or len(sub_idxl) < seam['total_pts']),
                    'segment_index': seg_counter_by_seam[si] + 1,
                    'covered_pt_indices': [int(v) for v in sub_idxl],
                    'covered_length_m': round(indices_length(seam['P_map'], sub_idxl), 5),
                    'overlap_length_m': round(ov_len, 4),
                    'wire_stickout_m': weld_res['wire_stickout_m'],
                    'work_angle_deg': weld_res['work_angle_deg'],
                    'travel_angle_deg': weld_res['travel_angle_deg'],
                    'roll_deg': weld_res['roll_deg'],
                    'approach_pose': weld_res['approach_pose'],
                    'weld_start': weld_res['weld_start'],
                    'weld_end': weld_res['weld_end'],
                    'retract_pose': weld_res['retract_pose'],
                    'weld_trajectory': weld_res['weld_trajectory'],
                    'min_fcl_clearance_mm': weld_res['min_fcl_clearance_mm'],
                    'min_tip_angle_deg': weld_res['min_tip_angle_deg'],
                    'min_margin_m': weld_res['min_margin_m'],
                    'min_limit_margin_deg': weld_res['min_limit_margin_deg'],
                    'min_singularity_sv': weld_res['min_singularity_sv'],
                    '_mean_com_z': weld_res['mean_com_z_m'],
                })

            if not verified_weld_tasks:
                continue

            # 惰性实测重排：若因无法安全进退枪剔除了部分焊段且实测得分已低于次优站，退回池中并优先评估宽裕站位
            if failed_run_ids and not cand.get('_lazy_checked', False):
                real_score = real_gain_pts * 10.0 + real_gain_len * 20.0 + real_prio_bonus + st_bonus * 5.0 + arm_side_bonus
                if real_score + 1e-6 < second_best_score:
                    cand['runs'] = [r for r in cand['runs'] if id(r) not in failed_run_ids]
                    cand['_lazy_checked'] = True
                    used_cand_idxs.discard(ci)
                    continue

            # 2. 阶段二：先按工艺焊序预排序，使末采集点 CAPn 紧邻首条焊缝 WELD1，同时传入外侧移动方向
            verified_weld_tasks.sort(key=lambda t: (t['weld_order'], t['seam_id'], t['segment_index']))
            q_first_weld = verified_weld_tasks[0]['approach_pose']['q_rad']
            u_outer = compute_outer_side_dir_dog(pose_map, we['wp_obb'], arm_xyz)
            st_seam_pts_arr = np.vstack(station_seam_pts) if station_seam_pts else np.zeros((0, 3), dtype=np.float64)
            tmp_prefix = f'{wid}-S{len(selected_stations) + 1}'
            capture_plan = plan_station_capture_viewpoints(
                tmp_prefix, pose_map, T_base, T_link0, T_l0_inv, T_wp_map,
                poly, dog_m, dog_mp, st_seam_pts_arr, surface_features,
                cfg, kin, torch_g, com_eval, aud,
                q_next_weld_hint=q_first_weld,
                u_outer_dog=u_outer,
            )
            if (
                capture_plan['planned_n'] < 1
                or capture_plan['min_fcl_clearance_mm'] < float(cfg['collision']['min_fcl_clearance_mm'])
                or capture_plan['min_tip_angle_deg'] < com_eval.work_min_tip
            ):
                # 无法在相机可视范围内获得至少 1 个无碰且重心稳定的采集点位时放弃该站位
                continue

            # 正式确认覆盖更新（阶段二采集 + 阶段三焊接均已 100% 复核通过）
            for (si, sub_idxl), wt in zip(pending_updates, verified_weld_tasks):
                seg_counter_by_seam[si] += 1
                wt['segment_index'] = seg_counter_by_seam[si]
                covered_by_seam[si].update(sub_idxl)

            sp = STANCE_MODES[mode]
            min_fcl = min(
                capture_plan['min_fcl_clearance_mm'],
                min(t['min_fcl_clearance_mm'] for t in verified_weld_tasks),
            )
            min_tip = min(
                capture_plan['min_tip_angle_deg'],
                min(t['min_tip_angle_deg'] for t in verified_weld_tasks),
            )
            min_mgn = min(t['min_margin_m'] for t in verified_weld_tasks)
            mean_z = float(np.mean([t['_mean_com_z'] for t in verified_weld_tasks]))
            st_status = 'STABLE' if (min_tip >= com_eval.warn_tip and min_mgn >= com_eval.warn_margin) else 'WARN'
            pose_wp = map_xyyaw_to_wp(T_wp_map, pose_map)

            selected_stations.append({
                'workpiece_id': wid,
                'workpiece_frame': we['frame_id'],
                'dog_pose_wp_xyyaw': [round(float(v), 5) for v in pose_wp],
                'dog_pose_map_xyyaw': [round(float(v), 5) for v in pose_map],
                'stance': mode,
                'stance_zh': STANCE_ZH[mode],
                'body_pose_detail': {
                    'z_m': round(float(sp['z']), 4),
                    'pitch_rad': round(float(sp['pitch']), 5),
                    'roll_rad': round(float(sp['roll']), 5),
                    'poly_half_x_m': round(float(sp['poly_x']), 4),
                    'poly_half_y_m': round(float(sp['poly_y']), 4),
                },
                'stability': {
                    'min_tip_angle_deg': round(float(min_tip), 2),
                    'min_margin_m': round(float(min_mgn), 4),
                    'mean_com_z_m': round(float(mean_z), 4),
                    'status': st_status,
                },
                'min_fcl_clearance_mm': round(float(min_fcl), 3),
                'scan_fov_valid_rate_pct': 100.0,
                'capture_plan': capture_plan,
                'weld_tasks': verified_weld_tasks,
                'scan_tasks': [],
            })

        # ======================================================================
        # Stage B：两级定向精化补全（恒定工件方位角稳姿 + 二级精细姿态，专攻拐角/U缝与残余未覆段）
        #   - B1（零增站升级）：直接在已选站位上补全 U 形/弧形/短缝，必要时整段替换碎片焊段；
        #   - B2（局部救援补站）：仅在 full_precision 且仍有残余未覆焊缝时，定向补充少量救援站位。
        # ======================================================================
        pcfg = cfg['planner'].get(quality, {})
        if pcfg.get('enable_stage_b_refine', True):
            min_clr_mm = float(cfg['collision']['min_fcl_clearance_mm'])
            min_sv = float(cfg['arm_model']['min_singularity_sv'])
            reach_max = float(cfg['arm_model']['nominal_reach_m']) + torch_g.tcp_offset_norm_m + 0.08
            standoff_m = float(cfg['precision_scan']['scan_standoff_m'])
            q_home = np.radians(np.asarray(cfg['robot']['home_q_deg'], dtype=np.float64))

            def _incomplete_seam_idxs() -> List[int]:
                return [
                    si for si, s in enumerate(seams)
                    if s['proc'].get('enabled', True)
                    and s['exposed_pts'] >= 2
                    and len(covered_by_seam[si]) < s['exposed_pts']
                ]

            def _make_weld_task_dict(si: int, sub_idxl: List[int], ov_len: float, is_split: bool, weld_res: Dict[str, Any]) -> Dict[str, Any]:
                seam = seams[si]
                return {
                    'seam_idx': si,
                    'seam_id': seam['id'],
                    'workpiece_id': wid,
                    'workpiece_frame': we['frame_id'],
                    'weld_order': seam['weld_order'],
                    'priority': seam['priority'],
                    'is_segmented': bool(is_split or len(sub_idxl) < seam['total_pts']),
                    'segment_index': seg_counter_by_seam[si] + 1,
                    'covered_pt_indices': [int(v) for v in sub_idxl],
                    'covered_length_m': round(indices_length(seam['P_map'], sub_idxl), 5),
                    'overlap_length_m': round(ov_len, 4),
                    'wire_stickout_m': weld_res['wire_stickout_m'],
                    'work_angle_deg': weld_res['work_angle_deg'],
                    'travel_angle_deg': weld_res['travel_angle_deg'],
                    'roll_deg': weld_res['roll_deg'],
                    'approach_pose': weld_res['approach_pose'],
                    'weld_start': weld_res['weld_start'],
                    'weld_end': weld_res['weld_end'],
                    'retract_pose': weld_res['retract_pose'],
                    'weld_trajectory': weld_res['weld_trajectory'],
                    'min_fcl_clearance_mm': weld_res['min_fcl_clearance_mm'],
                    'min_tip_angle_deg': weld_res['min_tip_angle_deg'],
                    'min_margin_m': weld_res['min_margin_m'],
                    'min_limit_margin_deg': weld_res['min_limit_margin_deg'],
                    'min_singularity_sv': weld_res['min_singularity_sv'],
                    '_mean_com_z': weld_res['mean_com_z_m'],
                }

            def _refresh_station_stats(st_obj: Dict[str, Any], st_idx: int) -> None:
                pose_m = st_obj['dog_pose_map_xyyaw']
                mode_m = st_obj['stance']
                T_b, T_l0, T_l0i, _, _, lgs, pl = make_station_transforms(pose_m, mode_m, arm_xyz, arm_rpy, base_off)
                dm, dp = com_eval.precompute_dog(T_b, lgs)
                st_obj['weld_tasks'].sort(key=lambda t: (t['weld_order'], t['seam_id'], t['segment_index']))
                all_pts = [seams[t['seam_idx']]['P_map'][t['covered_pt_indices']] for t in st_obj['weld_tasks'] if 'seam_idx' in t]
                if all_pts:
                    q_first_w = st_obj['weld_tasks'][0]['approach_pose']['q_rad'] if st_obj['weld_tasks'] else None
                    u_out_m = compute_outer_side_dir_dog(pose_m, we['wp_obb'], arm_xyz)
                    cap_new = plan_station_capture_viewpoints(
                        f'{wid}-S{st_idx + 1}', pose_m, T_b, T_l0, T_l0i, T_wp_map,
                        pl, dm, dp, np.vstack(all_pts), surface_features,
                        cfg, kin, torch_g, com_eval, aud,
                        q_next_weld_hint=q_first_w,
                        u_outer_dog=u_out_m,
                    )
                    if (
                        cap_new['planned_n'] >= 1
                        and cap_new['min_fcl_clearance_mm'] >= min_clr_mm
                        and cap_new['min_tip_angle_deg'] >= com_eval.work_min_tip
                    ):
                        st_obj['capture_plan'] = cap_new
                cap_cur = st_obj['capture_plan']
                w_tasks = st_obj['weld_tasks']
                min_f = min(cap_cur['min_fcl_clearance_mm'], min(t['min_fcl_clearance_mm'] for t in w_tasks))
                min_t = min(cap_cur['min_tip_angle_deg'], min(t['min_tip_angle_deg'] for t in w_tasks))
                min_m = min(t['min_margin_m'] for t in w_tasks)
                mz = float(np.mean([t.get('_mean_com_z', st_obj['stability']['mean_com_z_m']) for t in w_tasks]))
                st_obj['min_fcl_clearance_mm'] = round(float(min_f), 3)
                st_obj['stability'] = {
                    'min_tip_angle_deg': round(float(min_t), 2),
                    'min_margin_m': round(float(min_m), 4),
                    'mean_com_z_m': round(float(mz), 4),
                    'status': 'STABLE' if (min_t >= com_eval.warn_tip and min_m >= com_eval.warn_margin) else 'WARN',
                }

            # Stage B1：对已有站位执行零增站稳姿补全（不增加任何机器狗站位）
            rem_sids = _incomplete_seam_idxs()
            if rem_sids and selected_stations:
                if progress_cb:
                    progress_cb(0.75, f'{wid}: Stage B1 在已有 {len(selected_stations)} 个站位上执行恒定方位角稳姿补全...')
                for st_i, st in enumerate(selected_stations):
                    rem_now = _incomplete_seam_idxs()
                    if not rem_now:
                        break
                    pose_map = st['dog_pose_map_xyyaw']
                    mode = st['stance']
                    T_base, T_link0, T_l0_inv, T_base_inv, _, legs, poly = make_station_transforms(
                        pose_map, mode, arm_xyz, arm_rpy, base_off,
                    )
                    dog_m, dog_mp = com_eval.precompute_dog(T_base, legs)
                    p_sh = T_link0[:3, 3] + T_link0[:3, 2] * kin.D1
                    station_upgraded = False

                    for si in rem_now:
                        seam = seams[si]
                        proc = seam['proc']
                        P = seam['P_map']
                        stickout = float(proc['wire_stickout_m'])
                        for chunk in seam['chunks']:
                            if len(chunk) < 2 or all(pi in covered_by_seam[si] for pi in chunk):
                                continue
                            if float(np.min(np.linalg.norm(P[chunk] - p_sh[None, :], axis=1))) > reach_max:
                                continue

                            # 搜索恒定工件方位角稳姿候选 + （全精度下）二级精细切向候选
                            refine_runs = _find_azimuth_pass_runs(
                                seam, chunk, yaw_w,
                                T_base, T_link0, T_l0_inv, T_base_inv, pose_map, poly, dog_m, dog_mp,
                                kin, torch_g, com_eval, aud, min_clr_mm, min_sv,
                            )
                            if quality == 'full_precision':
                                refine_runs.extend(_find_best_pass_runs(
                                    si, seam, chunk, False, {}, None, False, standoff_m,
                                    T_base, T_link0, T_l0_inv, T_base_inv, pose_map, poly, dog_m, dog_mp,
                                    kin, torch_g, com_eval, aud, min_clr_mm, min_sv,
                                    enable_tier2=True,
                                ))
                            if not refine_runs:
                                continue

                            # 按新增覆盖点数降序，优先以单一完整连续焊段直接替换本站对该缝的残缺片段
                            refine_runs.sort(
                                key=lambda r: (len(set(r['pt_indices']) - covered_by_seam[si]), len(r['pt_indices']), r['min_clr_mm']),
                                reverse=True,
                            )
                            for rr in refine_runs[:4]:
                                new_gain = set(rr['pt_indices']) - covered_by_seam[si]
                                if not new_gain:
                                    continue
                                r_set = set(rr['pt_indices'])
                                # 若本站已有该缝的部分片段且新焊段是其严格超集，直接整段替换避免无谓拆分
                                existing_same = [
                                    ti_e for ti_e, wt_e in enumerate(st['weld_tasks'])
                                    if wt_e.get('seam_id') == seam['id'] and set(wt_e['covered_pt_indices']).issubset(r_set)
                                ]
                                if existing_same:
                                    sub_idxl = list(rr['pt_indices'])
                                    ov_len = 0.0
                                    is_split = len(sub_idxl) < seam['total_pts']
                                else:
                                    tr = _trim_run_to_uncovered(
                                        rr, seam, covered_by_seam[si],
                                        float(proc['min_segment_length_m']),
                                        float(proc['min_split_segment_length_m']),
                                        float(proc['overlap_length_m']),
                                        bool(proc['allow_short_full_seam']),
                                    )
                                    if tr is None:
                                        continue
                                    sub_idxl, _, ov_len, is_split = tr

                                w_ok, _, weld_res = plan_segment_weld_trajectory(
                                    seam['P_map'], seam['T_map'], seam['A_map'], sub_idxl,
                                    rr['roll_deg'], rr['work_angle_deg'], rr.get('travel_angle_deg', 0.0), stickout,
                                    pose_map, T_base, T_link0, T_l0_inv, T_wp_map, poly, dog_m, dog_mp,
                                    cfg, kin, torch_g, com_eval, aud,
                                    orient_mode=rr.get('orient_mode', 'tangent'),
                                    az_map_rad=float(rr.get('az_map_rad', 0.0)),
                                )
                                if not w_ok or weld_res is None:
                                    continue

                                new_wt = _make_weld_task_dict(si, sub_idxl, ov_len, is_split, weld_res)
                                if existing_same:
                                    # 替换为完整连续焊段并保留其原分段序号
                                    keep_seg_no = st['weld_tasks'][existing_same[0]]['segment_index']
                                    new_wt['segment_index'] = keep_seg_no
                                    for ti_del in reversed(existing_same):
                                        st['weld_tasks'].pop(ti_del)
                                    st['weld_tasks'].append(new_wt)
                                else:
                                    seg_counter_by_seam[si] += 1
                                    new_wt['segment_index'] = seg_counter_by_seam[si]
                                    st['weld_tasks'].append(new_wt)
                                covered_by_seam[si].update(sub_idxl)
                                station_upgraded = True
                                if all(pi in covered_by_seam[si] for pi in chunk):
                                    break

                    if station_upgraded:
                        _refresh_station_stats(st, st_i)

            # Stage B2：全精度档下，若经 B1 后仍有残余未覆焊缝，定向补充局部救援站位
            rem_after_b1 = _incomplete_seam_idxs()
            if rem_after_b1 and pcfg.get('enable_stage_b_extra_stations', False):
                if progress_cb:
                    progress_cb(0.80, f'{wid}: Stage B2 对残余 {len(rem_after_b1)} 条未满覆焊缝定向评估局部救援站位...')
                rescue_cands = _generate_rescue_candidates_for_seams(
                    wid, cfg, all_wp_entries, [seams[si] for si in rem_after_b1],
                    [st['dog_pose_map_xyyaw'] for st in selected_stations],
                )
                rescue_evals: List[Dict[str, Any]] = []
                for r_pose, r_mode in rescue_cands:
                    T_b, T_l0, T_l0i, T_bi, _, lgs, pl = make_station_transforms(r_pose, r_mode, arm_xyz, arm_rpy, base_off)
                    rep_h = aud.audit_pose(T_l0, T_b, q_home, check_fov=False, is_scan=True, early_stop_mm=min_clr_mm, use_esdf_skip=False)
                    if rep_h['collision'] or rep_h['min_clearance_mm'] < min_clr_mm:
                        continue
                    dm, dp = com_eval.precompute_dog(T_b, lgs)
                    p_sh = T_l0[:3, 3] + T_l0[:3, 2] * kin.D1
                    r_runs: List[Dict[str, Any]] = []
                    for si in rem_after_b1:
                        seam = seams[si]
                        P = seam['P_map']
                        for chunk in seam['chunks']:
                            if len(chunk) < 2 or all(pi in covered_by_seam[si] for pi in chunk):
                                continue
                            if float(np.min(np.linalg.norm(P[chunk] - p_sh[None, :], axis=1))) > reach_max:
                                continue
                            rrs = _find_azimuth_pass_runs(
                                seam, chunk, yaw_w,
                                T_b, T_l0, T_l0i, T_bi, r_pose, pl, dm, dp,
                                kin, torch_g, com_eval, aud, min_clr_mm, min_sv,
                            )
                            if rrs:
                                rrs.sort(key=lambda r: (len(set(r['pt_indices']) - covered_by_seam[si]), len(r['pt_indices'])), reverse=True)
                                best_r = dict(rrs[0])
                                best_r['seam_idx'] = si
                                best_r['seam_id'] = seam['id']
                                best_r['wire_stickout_m'] = float(seam['proc']['wire_stickout_m'])
                                r_runs.append(best_r)
                    if r_runs:
                        rescue_evals.append({'pose_map': list(r_pose), 'stance': r_mode, 'runs': r_runs})

                rescue_evals.sort(key=_cand_local_sort_key)
                used_r: set = set()
                while True:
                    best_r_choice = None
                    for ri, rc in enumerate(rescue_evals):
                        if ri in used_r:
                            continue
                        g_pts = 0
                        g_len = 0.0
                        t_runs = []
                        loc_cov: Dict[int, set] = {}
                        for rr in rc['runs']:
                            si = rr['seam_idx']
                            seam = seams[si]
                            proc = seam['proc']
                            cc = loc_cov.setdefault(si, set(covered_by_seam[si]))
                            tr = _trim_run_to_uncovered(
                                rr, seam, cc,
                                float(proc['min_segment_length_m']),
                                float(proc['min_split_segment_length_m']),
                                float(proc['overlap_length_m']),
                                bool(proc['allow_short_full_seam']),
                            )
                            if tr is None:
                                continue
                            sub_idxl, new_pts, ov_len, is_split = tr
                            cc.update(sub_idxl)
                            g_pts += len(new_pts)
                            g_len += indices_length(seam['P_map'], sub_idxl)
                            t_runs.append((rr, sub_idxl, new_pts, ov_len, is_split))
                        if g_pts == 0:
                            continue
                        sc = g_pts * 10.0 + g_len * 20.0 + float(stance_bonus_map.get(rc['stance'], 0.0)) * 5.0
                        if best_r_choice is None or sc > best_r_choice[0]:
                            best_r_choice = (sc, ri, rc, t_runs)
                    if best_r_choice is None:
                        break
                    _, ri, rc, t_runs = best_r_choice
                    used_r.add(ri)
                    pose_map, mode = rc['pose_map'], rc['stance']
                    T_b, T_l0, T_l0i, _, _, lgs, pl = make_station_transforms(pose_map, mode, arm_xyz, arm_rpy, base_off)
                    dm, dp = com_eval.precompute_dog(T_b, lgs)
                    v_tasks = []
                    st_pts = []
                    pend = []
                    for rr, sub_idxl, _, ov_len, is_split in t_runs:
                        si = rr['seam_idx']
                        seam = seams[si]
                        w_ok, _, wres = plan_segment_weld_trajectory(
                            seam['P_map'], seam['T_map'], seam['A_map'], sub_idxl,
                            rr['roll_deg'], rr['work_angle_deg'], rr.get('travel_angle_deg', 0.0), rr['wire_stickout_m'],
                            pose_map, T_b, T_l0, T_l0i, T_wp_map, pl, dm, dp,
                            cfg, kin, torch_g, com_eval, aud,
                            orient_mode=rr.get('orient_mode', 'tangent'),
                            az_map_rad=float(rr.get('az_map_rad', 0.0)),
                        )
                        if not w_ok or wres is None:
                            continue
                        st_pts.append(seam['P_map'][sub_idxl])
                        pend.append((si, sub_idxl))
                        v_tasks.append(_make_weld_task_dict(si, sub_idxl, ov_len, is_split, wres))
                    if not v_tasks:
                        continue
                    v_tasks.sort(key=lambda t: (t['weld_order'], t['seam_id'], t['segment_index']))
                    u_out_r = compute_outer_side_dir_dog(pose_map, we['wp_obb'], arm_xyz)
                    cap_p = plan_station_capture_viewpoints(
                        f'{wid}-S{len(selected_stations) + 1}', pose_map, T_b, T_l0, T_l0i, T_wp_map,
                        pl, dm, dp, np.vstack(st_pts), surface_features,
                        cfg, kin, torch_g, com_eval, aud,
                        q_next_weld_hint=v_tasks[0]['approach_pose']['q_rad'],
                        u_outer_dog=u_out_r,
                    )
                    if (
                        cap_p['planned_n'] < 1
                        or cap_p['min_fcl_clearance_mm'] < min_clr_mm
                        or cap_p['min_tip_angle_deg'] < com_eval.work_min_tip
                    ):
                        continue
                    for (si, sub_idxl), wt in zip(pend, v_tasks):
                        seg_counter_by_seam[si] += 1
                        wt['segment_index'] = seg_counter_by_seam[si]
                        covered_by_seam[si].update(sub_idxl)
                    sp = STANCE_MODES[mode]
                    min_f = min(cap_p['min_fcl_clearance_mm'], min(t['min_fcl_clearance_mm'] for t in v_tasks))
                    min_t = min(cap_p['min_tip_angle_deg'], min(t['min_tip_angle_deg'] for t in v_tasks))
                    min_m = min(t['min_margin_m'] for t in v_tasks)
                    mz = float(np.mean([t['_mean_com_z'] for t in v_tasks]))
                    pose_wp = map_xyyaw_to_wp(T_wp_map, pose_map)
                    selected_stations.append({
                        'workpiece_id': wid,
                        'workpiece_frame': we['frame_id'],
                        'dog_pose_wp_xyyaw': [round(float(v), 5) for v in pose_wp],
                        'dog_pose_map_xyyaw': [round(float(v), 5) for v in pose_map],
                        'stance': mode,
                        'stance_zh': STANCE_ZH[mode],
                        'body_pose_detail': {
                            'z_m': round(float(sp['z']), 4),
                            'pitch_rad': round(float(sp['pitch']), 5),
                            'roll_rad': round(float(sp['roll']), 5),
                            'poly_half_x_m': round(float(sp['poly_x']), 4),
                            'poly_half_y_m': round(float(sp['poly_y']), 4),
                        },
                        'stability': {
                            'min_tip_angle_deg': round(float(min_t), 2),
                            'min_margin_m': round(float(min_m), 4),
                            'mean_com_z_m': round(float(mz), 4),
                            'status': 'STABLE' if (min_t >= com_eval.warn_tip and min_m >= com_eval.warn_margin) else 'WARN',
                        },
                        'min_fcl_clearance_mm': round(float(min_f), 3),
                        'scan_fov_valid_rate_pct': 100.0,
                        'capture_plan': cap_p,
                        'weld_tasks': v_tasks,
                        'scan_tasks': [],
                    })

        if progress_cb:
            progress_cb(0.84, f'{wid}: 7 类不可达原因诊断与双口径覆盖统计...')

        # 独立 7 类不可达归因诊断
        audit_list, reason_totals = _diagnose_uncovered_7reasons(
            wid, cfg, seams, cands, covered_by_seam, kin, torch_g, com_eval, aud,
        )

        # 计算双分母 × 双颗粒度覆盖率
        all_full = sum(1 for a in audit_list if a['status'] == 'covered')
        all_tot_s = len(audit_list)
        all_cov_len = sum(a['covered_len_m'] for a in audit_list)
        all_tot_len = sum(a['total_len_m'] for a in audit_list)
        all_cov_pts = sum(a['covered_pts'] for a in audit_list)
        all_tot_pts = sum(a['total_pts'] for a in audit_list)

        exp_audits = [a for a in audit_list if a['exposed_pts'] >= 2 and a['exposed_len_m'] > 1e-4]
        exp_full = sum(1 for a in exp_audits if a['covered_pts'] >= a['exposed_pts'])
        exp_tot_s = len(exp_audits)
        exp_tot_len = sum(a['exposed_len_m'] for a in exp_audits)
        exp_tot_pts = sum(a['exposed_pts'] for a in exp_audits)

        def _pct(num: float, den: float) -> float:
            return round(100.0 * num / den, 1) if den > 1e-9 else 0.0

        coverage = {
            'all_annotated': {
                'full_seams': all_full,
                'total_seams': all_tot_s,
                'full_seam_pct': _pct(all_full, all_tot_s),
                'covered_len_m': round(all_cov_len, 5),
                'total_len_m': round(all_tot_len, 5),
                'len_pct': _pct(all_cov_len, all_tot_len),
                'covered_pts': all_cov_pts,
                'total_pts': all_tot_pts,
                'pt_pct': _pct(all_cov_pts, all_tot_pts),
            },
            'exposed_accessible': {
                'full_seams': exp_full,
                'total_seams': exp_tot_s,
                'full_seam_pct': _pct(exp_full, exp_tot_s),
                'covered_len_m': round(all_cov_len, 5),
                'total_len_m': round(exp_tot_len, 5),
                'len_pct': _pct(all_cov_len, exp_tot_len),
                'covered_pts': all_cov_pts,
                'total_pts': exp_tot_pts,
                'pt_pct': _pct(all_cov_pts, exp_tot_pts),
            },
        }

        if progress_cb:
            progress_cb(
                1.0,
                f"{wid}: 完成（{len(selected_stations)} 站 | 外露长度 {coverage['exposed_accessible']['len_pct']}% / "
                f"外露整缝 {coverage['exposed_accessible']['full_seams']}/{coverage['exposed_accessible']['total_seams']}）",
            )

        return {
            'workpiece_id': wid,
            'stations': selected_stations,
            'audit_list': audit_list,
            'coverage': coverage,
            'unreachable_breakdown': reason_totals,
            'elapsed_sec': round(time.time() - t0, 2),
        }
