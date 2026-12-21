"""
================================================================================
文件：core/dual_reach_planner.py
用途：单工件离线全局规划核心（双重可达性判定 + 五档多站姿择优 + 焊缝工艺顺序 +
      等弧长 10 mm 精配准扫描轨迹生成 + 2×2 双口径覆盖率 + 7 类不可达归因）。

核心算法流程：
  1. 预计算站位无关的 IL-PF170 扫描视场表 scan_fov_cache[(seam, pt, roll, wa)]；
  2. 生成绕工件外围与允许站姿组合的合法候选站位，多进程并行评估：
     对每个焊点同时验证：
       (a) 焊接可达（TCP 干伸长 10 mm，同分支解析 IK + 软限位 + σ_min + 84.6 kg CoM + 17 部件 FCL）；
       (b) 精配准扫描可达（激光焦点在 scan_standoff_m，解析 IK + 软限位 + σ_min + CoM + 17 部件 FCL + 硬 FOV）；
     仅当两项同时满足才计入有效覆盖，保证到站后既能扫到缝也能焊到缝；
  3. 带站姿稳定加权与分段/搭接约束的贪心集合覆盖选站；
  4. 对选中站位的全部焊段调用 scan_planner.plan_segment_scan_trajectory 生成 10 mm 等弧长
     扫描轨迹及 4 个标准关键点（ready/scan_start/scan_end/retreat），并对焊接可达结论做
     100% 精确 FCL（use_esdf_skip=False）复核，不对外导出实机焊接执行轨迹；
  5. 依据用户编排的焊缝先后顺序（seam_order / priority / enforce_strict_seam_order）
     编排站内任务顺序与跨站站序；
  6. 对所有未覆盖点执行 7 类独立不可达归因，输出双分母 × 双颗粒度覆盖率统计。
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
from .collision import ComponentCollisionAuditor
from .config_loader import ConfigProcessResolver
from .interfaces import WeldTrajectorySolverSlot
from .kinematics_zu7 import Zu7Kinematics
from .nav2d import dog_pose_valid, extract_env_boxes_2d, outward_dir, plan_transit_path_map, staging_pose
from .q2b_posture import STANCE_MODES, WholeBodyCoM, make_station_transforms
from .scan_planner import build_process_frame, plan_segment_scan_trajectory
from .torch_sensor import BentTorchSensorModel
from .transforms import inv_T, map_xyyaw_to_wp, unit, wp_pt_to_map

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
) -> List[Tuple[Tuple[float, float, float], str]]:
    """按五档站姿各自最佳退距、四边采样与 45° 避压块角位生成合法候选站位池。"""
    we = cfg['_wp_derived'][wid]
    xmin, xmax, ymin, ymax = we['wp_box']
    pcfg = cfg['planner'][quality]
    spacing = float(pcfg['candidate_spacing_m'])
    stance_dists = pcfg.get('stance_dists_m', {})
    stances = list(cfg['stability']['enabled_stances'])
    arm_xyz = cfg['robot']['dog_to_arm_xyz_m']
    deck_z = float(cfg['robot']['deck_top_z_m'])
    env_boxes = extract_env_boxes_2d(cfg)

    nx = max(5, int(round((xmax - xmin + 0.24) / spacing)) + 1)
    ny = max(4, int(round((ymax - ymin + 0.24) / spacing)) + 1)
    xs = np.linspace(xmin - 0.12, xmax + 0.12, nx)
    ys = np.linspace(ymin - 0.12, ymax + 0.12, ny)

    cands: List[Tuple[Tuple[float, float, float], str]] = []

    def add_if_ok(x: float, y: float, yaw: float, mode: str) -> None:
        pose = (round(float(x), 4), round(float(y), 4), round(float((yaw + math.pi) % (2.0 * math.pi) - math.pi), 4))
        if dog_pose_valid(pose, mode, all_wp_entries, arm_xyz, deck_z, extra_pad=0.02, arm_pad=0.10, env_boxes=env_boxes):
            cands.append((pose, mode))

    for mode in stances:
        dists = [float(v) for v in stance_dists.get(mode, [0.52, 0.70])]
        for d in dists:
            for x in xs:
                add_if_ok(float(x), ymin - d, +0.5 * math.pi, mode)
                add_if_ok(float(x), ymax + d, -0.5 * math.pi, mode)
            for y in ys:
                add_if_ok(xmin - d, float(y), 0.0, mode)
                add_if_ok(xmax + d, float(y), math.pi, mode)
            # 四个角位 45° 斜向站位（避开四角定位压块）
            for sx, sy in ((-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)):
                cx = (xmin if sx < 0 else xmax) + sx * (d * 0.78)
                cy = (ymin if sy < 0 else ymax) + sy * (d * 0.78)
                add_if_ok(cx, cy, math.atan2(-sy, -sx), mode)

    dedup_xy = float(pcfg.get('candidate_dedup_xy_m', 0.07))
    dedup_yaw = float(pcfg.get('candidate_dedup_yaw_rad', 0.18))
    uniq: List[Tuple[Tuple[float, float, float], str]] = []
    for p, m in cands:
        dup = False
        for up, um in uniq:
            dyaw = abs((p[2] - up[2] + math.pi) % (2.0 * math.pi) - math.pi)
            if um == m and math.hypot(p[0] - up[0], p[1] - up[1]) < dedup_xy and dyaw < dedup_yaw:
                dup = True
                break
        if not dup:
            uniq.append((p, m))
    return uniq


def _init_worker(wid: str, cfg: Dict[str, Any], seams_data: List[Dict[str, Any]]) -> None:
    """多进程子进程初始化：构建 FCL/ESDF/VTK 与站位无关的精配准扫描 FOV 缓存。"""
    kin = Zu7Kinematics.from_config(cfg, limit_margin_deg=float(cfg['arm_model']['min_limit_margin_deg']) + 0.5)
    torch_g = BentTorchSensorModel(cfg, kin)
    com_eval = WholeBodyCoM(cfg, torch_g.payload_mass_kg, torch_g.payload_centroid_m)
    aud = ComponentCollisionAuditor(wid, cfg, kin, torch_g, build_esdf=True)
    standoff_m = float(cfg['precision_scan']['scan_standoff_m'])
    T_focus_sen = torch_g.T_scan_focus_sensor(standoff_m)

    # 预计算与站位完全无关的 (seam, pt, roll, wa) 激光扫描 FOV 表与焊接/扫描目标坐标系
    fov_cache: Dict[Tuple[int, int, float, float], bool] = {}
    weld_frame_cache: Dict[Tuple[int, int, float, float], np.ndarray] = {}
    scan_frame_cache: Dict[Tuple[int, int, float, float], np.ndarray] = {}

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
                    F_scan, _ = build_process_frame(P[pi], T[pi], A[pi], r_rad, wa_rad, tr_rad, z_back_offset_m=0.0)
                    weld_frame_cache[key] = F_weld
                    scan_frame_cache[key] = F_scan
                    v_ok, _ = aud.check_sensor_fov(F_scan @ T_focus_sen, standoff_m=standoff_m)
                    fov_cache[key] = bool(v_ok)

    _W_CTX.clear()
    _W_CTX.update({
        'wid': wid,
        'cfg': cfg,
        'kin': kin,
        'torch_g': torch_g,
        'com_eval': com_eval,
        'aud': aud,
        'seams': seams_data,
        'fov_cache': fov_cache,
        'weld_frame_cache': weld_frame_cache,
        'scan_frame_cache': scan_frame_cache,
        'standoff_m': standoff_m,
    })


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
) -> List[Dict[str, Any]]:
    """对单条外露连续段执行独立单趟（焊接态或精配准扫描态）连续分支一致最优姿态搜索。

    返回满足门禁的候选段列表（按综合得分降序，最多保留前 3 个互异姿态以便双趟求交与 10mm 合成）。
    """
    proc = seam['proc']
    P = seam['P_map']
    max_step = float(proc['max_joint_step_rad'])
    mid_step = float(proc['midpoint_fcl_step_rad'])
    rolls = proc['roll_deg_candidates']
    work_angs = proc['work_angle_deg_candidates']
    min_seg_len = float(proc['min_segment_length_m'])
    allow_short_full = bool(proc['allow_short_full_seam'])

    candidates_found: List[Tuple[float, Dict[str, Any]]] = []
    for r_deg in rolls:
        front_bonus = 1 if abs(float(r_deg)) <= 20.0 else 0
        for wa_deg in work_angs:
            if is_scan and fov_hard and fov_cache is not None:
                has_pair = False
                prev_v = False
                for pi_c in chunk:
                    v_c = fov_cache[(si, pi_c, float(r_deg), float(wa_deg))]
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
                fkey = (si, pt_idx, float(r_deg), float(wa_deg))
                fov_ok = True if (not is_scan or fov_cache is None) else fov_cache[fkey]
                if is_scan and fov_hard and not fov_ok:
                    for bk, rec in list(active.items()):
                        flush_bid(bk, rec)
                    active = {}
                    continue

                F_tgt = frame_cache[fkey]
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
                )
                if best_for_pose is None or score > best_for_pose[0]:
                    best_for_pose = (score, {
                        'branch_id': int(bk),
                        'roll_deg': float(r_deg),
                        'work_angle_deg': float(wa_deg),
                        'pt_indices': idxl,
                        'qs': [q.tolist() for q in rec['ql']],
                        'min_clr_mm': round(float(min(rec['clrs'])), 3),
                        'min_tip_deg': round(float(min(rec['tips'])), 2),
                        'fov_rate': float(fov_rate),
                    })
            if best_for_pose is not None:
                candidates_found.append(best_for_pose)

    candidates_found.sort(key=lambda x: x[0], reverse=True)
    return [item[1] for item in candidates_found[:4]]


def _eval_candidate_station(cand: Tuple[Tuple[float, float, float], str]) -> Optional[Dict[str, Any]]:
    """评估单个候选 (pose_map, stance)：分别求焊接最优段与精配准扫描最优段并取双重可达交集。"""
    pose, mode = cand
    cfg = _W_CTX['cfg']
    kin: Zu7Kinematics = _W_CTX['kin']
    torch_g: BentTorchSensorModel = _W_CTX['torch_g']
    com_eval: WholeBodyCoM = _W_CTX['com_eval']
    aud: ComponentCollisionAuditor = _W_CTX['aud']
    seams = _W_CTX['seams']
    fov_cache = _W_CTX['fov_cache']
    weld_frames = _W_CTX['weld_frame_cache']
    scan_frames = _W_CTX['scan_frame_cache']
    standoff_m = _W_CTX['standoff_m']

    arm_xyz = cfg['robot']['dog_to_arm_xyz_m']
    arm_rpy = cfg['robot']['dog_to_arm_rpy_rad']
    base_off = cfg['arm_model']['kinematics'].get('base_offset_m', [0.0, 0.0, 0.0])
    min_clr_mm = float(cfg['collision']['min_fcl_clearance_mm'])
    min_sv = float(cfg['arm_model']['min_singularity_sv'])
    fov_hard = bool(cfg['precision_scan']['fov_hard_constraint'])
    reach_max = float(cfg['arm_model']['nominal_reach_m']) + torch_g.tcp_offset_norm_m + 0.08

    T_base, T_link0, T_l0_inv, T_base_inv, _, legs, poly = make_station_transforms(
        pose, mode, arm_xyz, arm_rpy, base_off,
    )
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
        min_seg_len = float(proc['min_segment_length_m'])
        allow_short_full = bool(proc['allow_short_full_seam'])

        for chunk in chunks:
            if len(chunk) < 2:
                continue
            if float(np.min(np.linalg.norm(P[chunk] - p_shoulder[None, :], axis=1))) > reach_max:
                continue

            # 1. 独立求解该站位的「焊接可达」最优姿态候选
            weld_cands = _find_best_pass_runs(
                si, seam, chunk, False, weld_frames, None, False, standoff_m,
                T_base, T_link0, T_l0_inv, T_base_inv, pose, poly, dog_m, dog_mp,
                kin, torch_g, com_eval, aud, min_clr_mm, min_sv,
            )
            if not weld_cands:
                continue

            # 2. 独立求解该站位的「精配准扫描可达（含硬 FOV）」最优姿态候选
            scan_cands = _find_best_pass_runs(
                si, seam, chunk, True, scan_frames, fov_cache, fov_hard, standoff_m,
                T_base, T_link0, T_l0_inv, T_base_inv, pose, poly, dog_m, dog_mp,
                kin, torch_g, com_eval, aud, min_clr_mm, min_sv,
            )
            if not scan_cands:
                continue

            # 3. 取焊接可达段与扫描可达段的最大连续公共交集（双重可达！）
            best_pair = None
            for wc in weld_cands:
                w_set = set(wc['pt_indices'])
                w_pos = {pt_i: k for k, pt_i in enumerate(wc['pt_indices'])}
                for sc in scan_cands:
                    # 找出同时在 wc 和 sc 中的最长连续索引片段
                    cur_sub: List[int] = []
                    subs: List[List[int]] = []
                    for pt_i in sc['pt_indices']:
                        if pt_i in w_set:
                            if not cur_sub or pt_i == cur_sub[-1] + 1:
                                cur_sub.append(pt_i)
                            else:
                                if len(cur_sub) >= 2:
                                    subs.append(cur_sub)
                                cur_sub = [pt_i]
                        else:
                            if len(cur_sub) >= 2:
                                subs.append(cur_sub)
                            cur_sub = []
                    if len(cur_sub) >= 2:
                        subs.append(cur_sub)
                    for sub in subs:
                        sub_len = indices_length(P, sub)
                        is_full = (len(sub) == seam['total_pts'])
                        if sub_len < min_seg_len and not (allow_short_full and is_full):
                            continue
                        same_orient_bonus = 2.0 if (wc['roll_deg'] == sc['roll_deg'] and wc['work_angle_deg'] == sc['work_angle_deg']) else 0.0
                        score = (
                            len(sub) * 100.0
                            + sub_len * 150.0
                            + same_orient_bonus
                            + min(wc['min_clr_mm'], sc['min_clr_mm'], 30.0) * 0.25
                            + min(wc['min_tip_deg'], sc['min_tip_deg'], 45.0) * 0.12
                        )
                        if best_pair is None or score > best_pair[0]:
                            sub_wqs = [wc['qs'][w_pos[pt_i]] for pt_i in sub]
                            # 附带备选扫描姿态（若 10 mm 加密采样遇到局部细节遮挡可平滑回退）
                            alt_scans = [
                                (alt['roll_deg'], alt['work_angle_deg'])
                                for alt in scan_cands
                                if set(sub).issubset(set(alt['pt_indices']))
                            ]
                            best_pair = (score, sub, sub_len, wc, sc, sub_wqs, alt_scans)

            if best_pair is not None:
                _, sub, sub_len, wc, sc, sub_wqs, alt_scans = best_pair
                runs.append({
                    'seam_idx': si,
                    'seam_id': seam['id'],
                    'pt_indices': sub,
                    'seg_len_m': float(sub_len),
                    'roll_deg': wc['roll_deg'],
                    'work_angle_deg': wc['work_angle_deg'],
                    'scan_roll_deg': sc['roll_deg'],
                    'scan_work_angle_deg': sc['work_angle_deg'],
                    'alt_scan_orients': alt_scans,
                    'travel_angle_deg': float(proc.get('travel_angle_deg', 0.0)),
                    'weld_qs': sub_wqs,
                    'fov_rate': sc['fov_rate'],
                })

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

            # 独立分层诊断：区分 weld_ik / scan_ik / com_unstable / fcl_collision / camera_fov_occluded / process_or_min_seg
            has_weld_ik = False
            has_scan_ik = False
            has_com = False
            has_fcl = False
            has_all_with_fov = False

            p_w = P[pi]
            near_sts = [sc for sc in st_cache if float(np.linalg.norm(p_w - sc[8])) <= reach_max]
            # 构造少量代表姿态加速诊断（优先前视与左右侧视）
            diag_rolls = [r for r in rolls if r in (0.0, 45.0, -45.0, 90.0, -90.0, 180.0)] or list(rolls[:4])
            diag_was = [was[0]] + ([was[1]] if len(was) > 1 else [])

            for r_deg in diag_rolls:
                if has_all_with_fov:
                    break
                r_rad = math.radians(float(r_deg))
                for wa_deg in diag_was:
                    if has_all_with_fov:
                        break
                    wa_rad = math.radians(float(wa_deg))
                    F_weld, _ = build_process_frame(p_w, T[pi], A[pi], r_rad, wa_rad, tr_rad, z_back_offset_m=stickout)
                    F_scan, _ = build_process_frame(p_w, T[pi], A[pi], r_rad, wa_rad, tr_rad, z_back_offset_m=0.0)
                    fov_ok, _ = aud.check_sensor_fov(F_scan @ T_focus_sen, standoff_m=standoff_m)

                    for pose, T_base, T_link0, T_l0_inv, T_base_inv, poly, dog_m, dog_mp, _ in near_sts:
                        sols_w = torch_g.solve_ik_for_tcp(T_l0_inv @ F_weld)
                        valid_w = [q for q, _ in sols_w if kin.within_soft_limits(q) and kin.linear_jacobian_sv_min(q) >= min_sv]
                        if not valid_w:
                            continue
                        has_weld_ik = True

                        sols_s = torch_g.solve_ik_for_scan_focus(T_l0_inv @ F_scan, standoff_m)
                        valid_s = [q for q, _ in sols_s if kin.within_soft_limits(q) and kin.linear_jacobian_sv_min(q) >= min_sv]
                        if not valid_s:
                            continue
                        has_scan_ik = True

                        # 校验 CoM
                        com_w_list = [
                            q for q in valid_w
                            if com_eval.evaluate(com_eval.compute_com(dog_m, dog_mp, T_link0, kin.fk_links(q)), pose, poly, phase='work')['ok']
                        ]
                        com_s_list = [
                            q for q in valid_s
                            if com_eval.evaluate(com_eval.compute_com(dog_m, dog_mp, T_link0, kin.fk_links(q)), pose, poly, phase='work')['ok']
                        ]
                        if not (com_w_list and com_s_list):
                            continue
                        has_com = True

                        # 校验 FCL（焊 + 扫均无碰）
                        w_fcl_ok = any(
                            aud.fast_esdf_prefilter(T_link0, T_base_inv, kin.fk_links(q))
                            and (not aud.audit_pose(T_link0, T_base, q, check_fov=False, is_scan=False, early_stop_mm=min_clr_mm, use_esdf_skip=False)['collision'])
                            for q in com_w_list[:2]
                        )
                        if not w_fcl_ok:
                            continue
                        s_fcl_ok = any(
                            aud.fast_esdf_prefilter(T_link0, T_base_inv, kin.fk_links(q))
                            and (not aud.audit_pose(T_link0, T_base, q, check_fov=False, standoff_m=standoff_m, is_scan=True, early_stop_mm=min_clr_mm, use_esdf_skip=False)['collision'])
                            for q in com_s_list[:2]
                        )
                        if not s_fcl_ok:
                            continue
                        has_fcl = True
                        if fov_ok or (not fov_hard):
                            has_all_with_fov = True
                            break

            if has_weld_ik and has_com and has_fcl:
                any_weld_ok = True
            if has_all_with_fov:
                any_scan_ok = True
                pt_reason[pi] = 'process_or_min_seg'
                point_state_codes[pi] = 3
            elif has_fcl and not fov_ok and fov_hard:
                pt_reason[pi] = 'camera_fov_occluded'
                point_state_codes[pi] = 2
            elif has_com:
                pt_reason[pi] = 'fcl_collision'
                point_state_codes[pi] = 3
            elif has_scan_ik:
                pt_reason[pi] = 'com_unstable'
                point_state_codes[pi] = 3
            elif has_weld_ik:
                pt_reason[pi] = 'scan_ik_or_reach_fail'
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
    """实现 WeldTrajectorySolverSlot：仅输出焊接可达性结论与精配准扫描规划，不导出焊接轨迹。"""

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
        cands = generate_candidate_stations(wid, cfg, all_wp_entries, quality=quality)

        if progress_cb:
            progress_cb(0.05, f'{wid}: 评估 {len(cands)} 个候选站位...')

        workers = min(int(cfg['planner'][quality].get('workers', 8)), os.cpu_count() or 4, max(1, len(cands)))
        valid_cands: List[Dict[str, Any]] = []
        if workers <= 1 or len(cands) <= 12:
            _init_worker(wid, cfg, seams)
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
            with mp_ctx.Pool(processes=workers, initializer=_init_worker, initargs=(wid, cfg, seams)) as pool:
                done = 0
                for res in pool.imap_unordered(_eval_candidate_station, cands, chunksize=4):
                    done += 1
                    if res is not None:
                        valid_cands.append(res)
                    if progress_cb and done % max(1, len(cands) // 12) == 0:
                        progress_cb(0.05 + 0.55 * (done / max(1, len(cands))), f'{wid}: 候选评估 {done}/{len(cands)}')

        # 确定性排序（消除多进程乱序）
        valid_cands.sort(key=lambda c: (c['stance'], round(c['pose_map'][0], 4), round(c['pose_map'][1], 4), round(c['pose_map'][2], 4)))

        if progress_cb:
            progress_cb(0.65, f'{wid}: 集合覆盖选站与精确 10mm 扫描轨迹合成...')

        # 主进程构建精确审查器（用于最终 100% 精确 FCL 复核与 10 mm 扫描规划）
        kin = Zu7Kinematics.from_config(cfg, limit_margin_deg=float(cfg['arm_model']['min_limit_margin_deg']) + 0.5)
        torch_g = BentTorchSensorModel(cfg, kin)
        com_eval = WholeBodyCoM(cfg, torch_g.payload_mass_kg, torch_g.payload_centroid_m)
        aud = ComponentCollisionAuditor(wid, cfg, kin, torch_g, build_esdf=True)
        arm_xyz = cfg['robot']['dog_to_arm_xyz_m']
        arm_rpy = cfg['robot']['dog_to_arm_rpy_rad']
        base_off = cfg['arm_model']['kinematics'].get('base_offset_m', [0.0, 0.0, 0.0])
        min_clr_mm = float(cfg['collision']['min_fcl_clearance_mm'])
        stance_bonus_map = cfg['stability'].get('stance_preference_bonus', {})

        covered_by_seam: Dict[int, set] = {i: set() for i in range(len(seams))}
        seg_counter_by_seam: Dict[int, int] = {i: 0 for i in range(len(seams))}
        used_cand_idxs: set = set()
        selected_stations: List[Dict[str, Any]] = []

        # 贪心集合覆盖选站 + 精确 10 mm 扫描合成闭环
        while True:
            best_choice = None
            for ci, cand in enumerate(valid_cands):
                if ci in used_cand_idxs:
                    continue
                gain_pts = 0
                gain_len = 0.0
                prio_bonus = 0.0
                trimmed_runs = []
                for run in cand['runs']:
                    si = run['seam_idx']
                    seam = seams[si]
                    proc = seam['proc']
                    tr = _trim_run_to_uncovered(
                        run, seam, covered_by_seam[si],
                        float(proc['min_segment_length_m']),
                        float(proc['min_split_segment_length_m']),
                        float(proc['overlap_length_m']),
                        bool(proc['allow_short_full_seam']),
                    )
                    if tr is None:
                        continue
                    sub_idxl, new_pts, ov_len, is_split = tr
                    gain_pts += len(new_pts)
                    gain_len += indices_length(seam['P_map'], sub_idxl)
                    # 越靠前焊序给予轻微加权，帮助同收益时优先覆写重要缝
                    prio_bonus += 1.0 / (1.0 + 0.05 * seam['weld_order'])
                    trimmed_runs.append((run, sub_idxl, new_pts, ov_len, is_split))
                if gain_pts == 0:
                    continue
                st_bonus = float(stance_bonus_map.get(cand['stance'], 0.0))
                score = gain_pts * 10.0 + gain_len * 20.0 + prio_bonus + st_bonus * 5.0
                if best_choice is None or score > best_choice[0]:
                    best_choice = (score, ci, cand, trimmed_runs)

            if best_choice is None:
                break

            _, ci, cand, trimmed_runs = best_choice
            used_cand_idxs.add(ci)

            pose_map = cand['pose_map']
            mode = cand['stance']
            T_base, T_link0, T_l0_inv, _, _, legs, poly = make_station_transforms(
                pose_map, mode, arm_xyz, arm_rpy, base_off,
            )
            dog_m, dog_mp = com_eval.precompute_dog(T_base, legs)

            verified_tasks = []
            for run, sub_idxl, new_pts, ov_len, is_split in trimmed_runs:
                si = run['seam_idx']
                seam = seams[si]
                # 1. 精确复核焊接可达结论（不含焊接执行轨迹导出）
                idx_pos_map = {pt_i: k for k, pt_i in enumerate(run['pt_indices'])}
                sub_weld_qs = [run['weld_qs'][idx_pos_map[pt_i]] for pt_i in sub_idxl]
                w_ok, weld_conc = self.evaluate_weld_reachability(
                    sub_weld_qs, T_link0, T_base, pose_map, poly, dog_m, dog_mp,
                    run['roll_deg'], run['work_angle_deg'], run['travel_angle_deg'],
                    kin, com_eval, aud, min_clr_mm,
                )
                if not w_ok:
                    continue

                # 2. 使用扫描最优姿态（含备选回退姿态）精确合成 10 mm 等弧长精配准扫描轨迹（100% 精确 FCL）
                scan_orients = [(run.get('scan_roll_deg', run['roll_deg']), run.get('scan_work_angle_deg', run['work_angle_deg']))]
                for alt_o in run.get('alt_scan_orients', []):
                    if alt_o not in scan_orients:
                        scan_orients.append(alt_o)
                s_ok, scan_res = False, None
                for sr_deg, swa_deg in scan_orients:
                    s_ok, _, scan_res = plan_segment_scan_trajectory(
                        seam['P_map'], seam['T_map'], seam['A_map'], sub_idxl,
                        sr_deg, swa_deg, run['travel_angle_deg'],
                        pose_map, T_base, T_link0, T_l0_inv, T_wp_map, poly, dog_m, dog_mp,
                        cfg, kin, torch_g, com_eval, aud,
                    )
                    if s_ok and scan_res is not None:
                        break
                if not s_ok or scan_res is None:
                    continue

                seg_counter_by_seam[si] += 1
                covered_by_seam[si].update(sub_idxl)
                verified_tasks.append({
                    'seam_idx': si,
                    'seam_id': seam['id'],
                    'workpiece_id': wid,
                    'workpiece_frame': we['frame_id'],
                    'weld_order': seam['weld_order'],
                    'priority': seam['priority'],
                    'scan_mode': scan_res['scan_mode'],
                    'is_segmented': bool(is_split or len(sub_idxl) < seam['total_pts']),
                    'segment_index': seg_counter_by_seam[si],
                    'covered_pt_indices': [int(v) for v in sub_idxl],
                    'covered_length_m': round(indices_length(seam['P_map'], sub_idxl), 5),
                    'overlap_length_m': round(ov_len, 4),
                    'pose_convention': 'extrinsic_xyz_rpy_rad_plus_xyzw_quat',
                    'key_poses': scan_res['key_poses'],
                    'scan_trajectory': scan_res['scan_trajectory'],
                    'weld_reachability': weld_conc,
                    '_scan_min_fcl': scan_res['min_fcl_clearance_mm'],
                    '_scan_min_tip': scan_res['min_tip_angle_deg'],
                    '_scan_min_margin': scan_res['min_margin_m'],
                    '_scan_mean_com_z': scan_res['mean_com_z_m'],
                    '_scan_fov_pct': scan_res['fov_valid_rate_pct'],
                })

            if not verified_tasks:
                continue

            sp = STANCE_MODES[mode]
            min_fcl = min(min(t['_scan_min_fcl'], t['weld_reachability']['min_fcl_clearance_mm']) for t in verified_tasks)
            min_tip = min(min(t['_scan_min_tip'], t['weld_reachability']['min_tip_angle_deg']) for t in verified_tasks)
            min_mgn = min(min(t['_scan_min_margin'], t['weld_reachability']['min_margin_m']) for t in verified_tasks)
            mean_z = float(np.mean([t['_scan_mean_com_z'] for t in verified_tasks]))
            fov_pct = float(np.mean([t['_scan_fov_pct'] for t in verified_tasks]))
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
                'scan_fov_valid_rate_pct': round(float(fov_pct), 1),
                'scan_tasks': verified_tasks,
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
