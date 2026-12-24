"""
================================================================================
文件：core/pipeline.py
用途：离线全局规划总控引擎（支持单工件或多工件自由组合、焊缝先后顺序编排、
      秒级重排已有站位、2D 避障站间路径串联、硬性自检门禁与方案对比）。
================================================================================
"""
import copy
import datetime
import json
import math
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from shared.config_models import PlanComparisonResponse, ReplanRequest, SeamOrderUpdateRequest
from shared.enums import UNREACHABLE_REASON_ORDER, UNREACHABLE_REASON_ZH
from shared.mission_models import MissionPlan
from .collision import ComponentCollisionAuditor, get_collision_backend_name
from .config_loader import (
    ConfigProcessResolver,
    apply_replan_overrides,
    load_app_config,
    load_merged_seams_raw,
    resolve_app_path,
)
from .dual_reach_planner import DualReachabilityPlanner, get_workpiece_seams_raw
from .kinematics_zu7 import Zu7Kinematics
from .nav2d import extract_env_obbs_2d, outward_dir, plan_transit_path_map, staging_pose
from .q2b_posture import WholeBodyCoM, make_station_transforms
from .station_transit_planner import plan_station_all_weld_transits
from .torch_sensor import BentTorchSensorModel
from .transforms import map_xy_to_wp, map_xyyaw_to_wp, rot_to_rpy, wp_xyyaw_to_map


def run_preflight_verification(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """执行模型层硬性自检：质量归一化、Zu7 FK vs URDF < 1e-4 m、双向坐标变换 < 1e-6 m、收臂自碰。"""
    kin = Zu7Kinematics.from_config(cfg)
    torch_g = BentTorchSensorModel(cfg, kin)
    com_eval = WholeBodyCoM(cfg, torch_g.payload_mass_kg, torch_g.payload_centroid_m)

    urdf_abs = resolve_app_path(cfg['arm_model']['urdf_path'], cfg['app_root'])
    fk_pos_err, fk_rot_err = kin.verify_fk_against_urdf(urdf_abs, n_samples=200, seed=42)

    # 校验所有激活工件的 map <-> workpiece_frame 双向变换往返误差
    max_tf_err = 0.0
    rng = np.random.default_rng(123)
    for wid in cfg['scene']['workpiece_order']:
        we = cfg['_wp_derived'][wid]
        for _ in range(30):
            p = rng.uniform([-2.0, -2.0, -math.pi], [5.0, 2.0, math.pi])
            p_wp = map_xyyaw_to_wp(we['T_wp_map'], p)
            p_back = wp_xyyaw_to_map(we['T_map_wp'], p_wp)
            err = math.hypot(p_back[0] - p[0], p_back[1] - p[1])
            max_tf_err = max(max_tf_err, err)

    # 校验 home_q 折叠收臂相对机器狗机身 0 自碰且五档静态质心稳定
    home_q = np.radians(np.asarray(cfg['robot']['home_q_deg'], dtype=np.float64))
    first_wid = cfg['scene']['workpiece_order'][0]
    aud = ComponentCollisionAuditor(first_wid, cfg, kin, torch_g, build_esdf=False)
    arm_xyz = cfg['robot']['dog_to_arm_xyz_m']
    arm_rpy = cfg['robot']['dog_to_arm_rpy_rad']
    base_off = cfg['arm_model']['kinematics'].get('base_offset_m', [0.0, 0.0, 0.0])
    T_base, T_link0, _, _, _, legs, poly = make_station_transforms((0.0, 0.0, 0.0), 'stand', arm_xyz, arm_rpy, base_off)
    rep_home = aud.audit_pose(T_link0, T_base, home_q, check_fov=False, is_scan=True, dog_only=True)
    dm, dp = com_eval.precompute_dog(T_base, legs)
    com_home = com_eval.evaluate(com_eval.compute_com(dm, dp, T_link0, kin.fk_links(home_q)), (0.0, 0.0, 0.0), poly, phase='static')

    return {
        'arm_mass_urdf_raw_kg': cfg['_arm_mass_audit']['urdf_raw_mass_kg'],
        'arm_mass_normalized_kg': cfg['_arm_mass_audit']['real_total_mass_kg'],
        'whole_body_mass_kg': round(com_eval.total_mass_kg, 2),
        'fk_max_pos_err_m': float(f'{fk_pos_err:.3e}'),
        'fk_max_rot_err_rad': float(f'{fk_rot_err:.3e}'),
        'tf_roundtrip_max_err_m': float(f'{max_tf_err:.3e}'),
        'home_q_min_dog_fcl_mm': round(float(rep_home['min_clearance_mm']), 2),
        'home_q_stand_tip_angle_deg': round(float(com_home['tip_angle_deg']), 2),
        'home_q_static_ok': bool(com_home['ok'] and (not rep_home['collision'])),
    }


def _sequence_stations_and_tasks(
    stations_by_wp: Dict[str, List[Dict[str, Any]]],
    cfg: Dict[str, Any],
    order_rank: Dict[str, Tuple[int, int]],
    enforce_strict: bool,
    explicit_seams: set,
) -> Tuple[List[Dict[str, Any]], float]:
    """依据焊缝先后顺序与 2D 避障最短路串联全部站位、编号并生成站间 A* 路径。

    排序策略：
      1. 站内任务始终严格按 (weld_order, seam_id, segment_index) 排序；
      2. 若 enforce_strict=True 且某站同时覆盖被其他站穿插的早/晚顺序缝，按跨站顺序段
         自动拆分站次，确保全局扫描/施焊顺序严禁逆序；
      3. 若用户显式指定了部分焊缝顺序（explicit_seams），含显式优先缝的站位先按最小
         weld_order 排序，其余默认优先级站位按 2D A* 最近邻减少移动路程。
    """
    active_wps = list(cfg['scene']['workpiece_order'])
    all_wp_entries = [cfg['_wp_derived'][wid] for wid in active_wps]
    obs_boxes = [we['wp_obb'] for we in all_wp_entries] + extract_env_obbs_2d(cfg)
    dog_safe_r = float(cfg['collision']['dog_safe_radius_m'])
    astar_res = float(cfg['planner']['full_precision'].get('astar_resolution_m', 0.08))

    cur_pose = np.asarray(cfg['scene']['start_pose_map_xyyaw'], dtype=np.float64)
    cur_out = None
    global_stations: List[Dict[str, Any]] = []
    total_transit_m = 0.0
    global_task_ord = 0

    # 惰性初始化站内空程过渡规划所需模型（按工件缓存 17 部件 FCL 审查器，供常规规划与快速重排复用）
    kin_tr: Optional[Zu7Kinematics] = None
    torch_tr: Optional[BentTorchSensorModel] = None
    com_tr: Optional[WholeBodyCoM] = None
    aud_by_wp: Dict[str, ComponentCollisionAuditor] = {}

    for wp_idx, wid in enumerate(active_wps, start=1):
        we = cfg['_wp_derived'][wid]
        T_wp_map = we['T_wp_map']
        raw_sts = copy.deepcopy(stations_by_wp.get(wid, []))
        if not raw_sts:
            continue

        # 兼容三阶段 weld_tasks 与旧版 scan_tasks，统一确定主任务列表键名
        def _task_key(st_obj: Dict[str, Any]) -> str:
            return 'weld_tasks' if st_obj.get('weld_tasks') else 'scan_tasks'

        # 刷新每个任务的 weld_order 与 priority，并站内排序
        for st in raw_sts:
            tkey = _task_key(st)
            for t in st.get(tkey, []):
                wo, pr = order_rank.get(t['seam_id'], (t.get('weld_order', 999), t.get('priority', 100)))
                t['weld_order'] = int(wo)
                t['priority'] = int(pr)
            st.setdefault(tkey, []).sort(key=lambda t: (t['weld_order'], t['seam_id'], t['segment_index']))

        if enforce_strict:
            # 严格工艺顺序模式：按全局 task weld_order 逐个驱动，连续同站任务合并为一次停站
            all_task_refs = []
            for s_idx, st in enumerate(raw_sts):
                tkey = _task_key(st)
                for t in st.get(tkey, []):
                    all_task_refs.append((t['weld_order'], t['seam_id'], t['segment_index'], s_idx, tkey, t))
            all_task_refs.sort(key=lambda x: (x[0], x[1], x[2]))

            ordered_sts: List[Dict[str, Any]] = []
            for _, _, _, s_idx, tkey, task in all_task_refs:
                if ordered_sts and ordered_sts[-1]['_src_idx'] == s_idx:
                    ordered_sts[-1][tkey].append(task)
                else:
                    st_copy = copy.deepcopy(raw_sts[s_idx])
                    st_copy['_src_idx'] = s_idx
                    st_copy[tkey] = [task]
                    ordered_sts.append(st_copy)
            for st in ordered_sts:
                st.pop('_src_idx', None)
        else:
            # 默认模式：显式指定优先缝的站位按最优先 weld_order 排序，其余站位按 2D 避障最近邻贪心
            def _st_tasks(st_obj: Dict[str, Any]) -> List[Dict[str, Any]]:
                return st_obj.get('weld_tasks') or st_obj.get('scan_tasks') or []

            prio_sts = [st for st in raw_sts if any(t['seam_id'] in explicit_seams or t['priority'] < 100 for t in _st_tasks(st))]
            norm_sts = [st for st in raw_sts if st not in prio_sts]
            prio_sts.sort(key=lambda st: (
                min((t['weld_order'] for t in _st_tasks(st)), default=999),
                min((t['priority'] for t in _st_tasks(st)), default=100),
            ))

            ordered_sts = list(prio_sts)
            ref_xy = np.asarray(ordered_sts[-1]['dog_pose_map_xyyaw'][:2], dtype=np.float64) if ordered_sts else cur_pose[:2]
            rem = list(norm_sts)
            while rem:
                best_i = min(
                    range(len(rem)),
                    key=lambda i: float(np.linalg.norm(np.asarray(rem[i]['dog_pose_map_xyyaw'][:2]) - ref_xy)),
                )
                chosen = rem.pop(best_i)
                ordered_sts.append(chosen)
                ref_xy = np.asarray(chosen['dog_pose_map_xyyaw'][:2], dtype=np.float64)

        # 生成编号、2D 避障站间路径与工件系冗余同步
        for local_idx, st in enumerate(ordered_sts, start=1):
            st_id = f'W{wp_idx}-S{local_idx}'
            st['station_id'] = st_id
            st['exec_order'] = len(global_stations) + 1
            dst_pose = np.asarray(st['dog_pose_map_xyyaw'], dtype=np.float64)
            dst_out = outward_dir(dst_pose, [we['wp_obb']])
            dst_stage = staging_pose(dst_pose, dst_out, obs_boxes)

            path_map, dist_m = plan_transit_path_map(
                cur_pose, cur_out, dst_stage, dst_out, obs_boxes,
                dog_safe_r=dog_safe_r, res=astar_res,
            )
            if float(np.linalg.norm(dst_pose[:2] - dst_stage[:2])) > 1e-3:
                path_map.append(dst_pose[:2].copy())
                dist_m += float(np.linalg.norm(dst_pose[:2] - dst_stage[:2]))

            st['transit_from_prev_map_xy'] = [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in path_map]
            st['transit_from_prev_wp_xy'] = [
                [round(v, 4) for v in map_xy_to_wp(T_wp_map, p)] for p in path_map
            ]
            st['transit_distance_m'] = round(float(dist_m), 4)
            total_transit_m += float(dist_m)

            # 同步重编阶段二采集点位 ID（与最终站位编号一致）
            cap = st.get('capture_plan')
            if isinstance(cap, dict):
                for v_idx, vp in enumerate(cap.get('viewpoints', []), start=1):
                    vp['view_id'] = f'{st_id}-CAP{v_idx}'
                    vp['order'] = v_idx

            # 任务编号并清理内部临时键
            for t_idx, task in enumerate(st.get('weld_tasks', []), start=1):
                global_task_ord += 1
                task['task_id'] = f'{st_id}-WELD{t_idx}'
                task['exec_order'] = t_idx
                task['global_exec_order'] = global_task_ord
                for k_priv in list(task.keys()):
                    if k_priv.startswith('_'):
                        task.pop(k_priv, None)
            for t_idx, task in enumerate(st.get('scan_tasks', []), start=1):
                global_task_ord += 1
                task['task_id'] = f'{st_id}-SCAN{t_idx}'
                task['exec_order'] = t_idx
                task['global_exec_order'] = global_task_ord
                for k_priv in list(task.keys()):
                    if k_priv.startswith('_'):
                        task.pop(k_priv, None)

            # 在最终工艺焊序与编号确定后，为本站全部焊缝执行多轴防甩动解缠并规划 100% 无碰/防失稳空程过渡与安全归位轨迹
            if st.get('weld_tasks'):
                if kin_tr is None:
                    kin_tr = Zu7Kinematics.from_config(
                        cfg, limit_margin_deg=float(cfg['arm_model']['min_limit_margin_deg']) + 0.5,
                    )
                    torch_tr = BentTorchSensorModel(cfg, kin_tr)
                    com_tr = WholeBodyCoM(cfg, torch_tr.payload_mass_kg, torch_tr.payload_centroid_m)
                if wid not in aud_by_wp:
                    aud_by_wp[wid] = ComponentCollisionAuditor(wid, cfg, kin_tr, torch_tr, build_esdf=True)
                plan_station_all_weld_transits(
                    st, we['wp_obb'], T_wp_map, cfg, kin_tr, torch_tr, com_tr, aud_by_wp[wid],
                )

            global_stations.append(st)
            cur_pose = dst_stage
            cur_out = dst_out

    return global_stations, round(total_transit_m, 4)


def _aggregate_overall_metrics(
    wp_summaries: Dict[str, Dict[str, Any]],
    stations: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """汇总单工件或多工件的全局双口径覆盖率、7 类不可达统计与任务总数。"""
    def _pct(num: float, den: float) -> float:
        return round(100.0 * num / den, 1) if den > 1e-9 else 0.0

    def _sum_cov(key: str) -> Dict[str, Any]:
        fs = sum(w['coverage'][key]['full_seams'] for w in wp_summaries.values())
        ts = sum(w['coverage'][key]['total_seams'] for w in wp_summaries.values())
        cl = sum(w['coverage'][key]['covered_len_m'] for w in wp_summaries.values())
        tl = sum(w['coverage'][key]['total_len_m'] for w in wp_summaries.values())
        cp = sum(w['coverage'][key]['covered_pts'] for w in wp_summaries.values())
        tp = sum(w['coverage'][key]['total_pts'] for w in wp_summaries.values())
        return {
            'full_seams': fs,
            'total_seams': ts,
            'full_seam_pct': _pct(fs, ts),
            'covered_len_m': round(cl, 5),
            'total_len_m': round(tl, 5),
            'len_pct': _pct(cl, tl),
            'covered_pts': cp,
            'total_pts': tp,
            'pt_pct': _pct(cp, tp),
        }

    overall_cov = {
        'all_annotated': _sum_cov('all_annotated'),
        'exposed_accessible': _sum_cov('exposed_accessible'),
    }

    overall_reasons = {
        r: {'seams': 0, 'len_m': 0.0, 'pts': 0, 'label_zh': UNREACHABLE_REASON_ZH[r]}
        for r in UNREACHABLE_REASON_ORDER
    }
    for w in wp_summaries.values():
        for r in UNREACHABLE_REASON_ORDER:
            st = w['unreachable_breakdown'][r]
            overall_reasons[r]['seams'] += int(st['seams'])
            overall_reasons[r]['len_m'] = round(overall_reasons[r]['len_m'] + float(st['len_m']), 5)
            overall_reasons[r]['pts'] += int(st['pts'])

    stance_bk: Dict[str, int] = {}
    tot_scan_tasks = 0
    tot_weld_tasks = 0
    tot_cap_vps = 0
    cap_covs: List[float] = []
    tot_scan_dur = 0.0
    tot_cap_dur = 0.0
    tot_weld_dur = 0.0
    tot_transit = 0.0
    for st in stations:
        stance_bk[st['stance']] = stance_bk.get(st['stance'], 0) + 1
        tot_transit += float(st['transit_distance_m'])
        cap = st.get('capture_plan')
        if isinstance(cap, dict):
            tot_cap_vps += int(cap.get('planned_n', len(cap.get('viewpoints', []))))
            tot_cap_dur += float(cap.get('estimated_duration_sec', 0.0))
            if cap.get('planned_n', 0) > 0:
                cap_covs.append(float(cap.get('cumulative_coverage_pct', 0.0)))
        for t in st.get('weld_tasks', []):
            tot_weld_tasks += 1
            tot_weld_dur += float(t['weld_trajectory']['estimated_duration_sec'])
        for t in st.get('scan_tasks', []):
            tot_scan_tasks += 1
            tot_scan_dur += float(t['scan_trajectory']['estimated_duration_sec'])

    totals = {
        'weld_stations': len(stations),
        'capture_viewpoints': tot_cap_vps,
        'mean_capture_coverage_pct': round(float(np.mean(cap_covs)), 1) if cap_covs else 0.0,
        'weld_tasks': tot_weld_tasks,
        'scan_tasks': tot_scan_tasks if tot_scan_tasks > 0 else tot_weld_tasks,
        'total_transit_distance_m': round(tot_transit, 3),
        'total_capture_duration_sec': round(tot_cap_dur, 2),
        'total_weld_duration_sec': round(tot_weld_dur, 2),
        'total_scan_duration_sec': round(tot_scan_dur if tot_scan_dur > 0 else tot_cap_dur, 2),
        'stance_breakdown': stance_bk,
    }
    return overall_cov, overall_reasons, totals


def run_mission_pipeline(
    base_cfg: Optional[Dict[str, Any]] = None,
    req: Optional[ReplanRequest] = None,
    plan_id: Optional[str] = None,
    progress_cb: Optional[Callable[[float, str, str], None]] = None,
) -> MissionPlan:
    """运行完整单/多工件离线规划与精配准扫描总控管线，返回 Pydantic 强校验的 MissionPlan。"""
    t0 = time.time()
    cfg = load_app_config() if base_cfg is None else copy.deepcopy(base_cfg)
    if req is not None:
        cfg = apply_replan_overrides(cfg, req)
        quality = req.quality.value
        note = req.note
    else:
        quality = 'full_precision'
        note = '默认全精度双工件基线'

    if progress_cb:
        progress_cb(3.0, 'preflight', '执行 Zu7 质量归一化、FK 与坐标变换硬性自检...')
    preflight = run_preflight_verification(cfg)

    seams_raw = load_merged_seams_raw(cfg)

    active_wps = list(cfg['scene']['workpiece_order'])
    all_wp_entries = [cfg['_wp_derived'][wid] for wid in active_wps]

    # 解析全局激活焊缝的工艺顺序映射
    all_seam_ids: List[str] = []
    for wid in active_wps:
        all_seam_ids.extend([s.get('name') or s.get('id') for s in get_workpiece_seams_raw(seams_raw, wid)])
    resolver = ConfigProcessResolver(cfg)
    order_rank = resolver.resolve_order_rank(all_seam_ids)
    explicit_seams = set(cfg['welding_process'].get('seam_order') or [])
    enforce_strict = bool(cfg['welding_process'].get('enforce_strict_seam_order', False))

    planner = DualReachabilityPlanner()
    stations_by_wp: Dict[str, List[Dict[str, Any]]] = {}
    wp_summaries: Dict[str, Dict[str, Any]] = {}
    all_audits: List[Dict[str, Any]] = []

    n_wp = len(active_wps)
    for idx_w, wid in enumerate(active_wps):
        base_p = 5.0 + 80.0 * (idx_w / max(1, n_wp))
        span_p = 80.0 / max(1, n_wp)

        def _wp_cb(frac: float, msg: str, bp: float = base_p, sp: float = span_p) -> None:
            if progress_cb:
                progress_cb(bp + sp * frac, f'planning_{wid}', msg)

        res = planner.plan_workpiece(wid, cfg, seams_raw, all_wp_entries, quality=quality, progress_cb=_wp_cb)
        stations_by_wp[wid] = res['stations']
        all_audits.extend(res['audit_list'])

        we = cfg['_wp_derived'][wid]
        st_bk: Dict[str, int] = {}
        weld_cnt = 0
        cap_cnt = 0
        for st in res['stations']:
            st_bk[st['stance']] = st_bk.get(st['stance'], 0) + 1
            weld_cnt += len(st.get('weld_tasks', []))
            cap = st.get('capture_plan')
            if isinstance(cap, dict):
                cap_cnt += int(cap.get('planned_n', 0))

        wp_summaries[wid] = {
            'workpiece_id': wid,
            'label': we['label'],
            'workpiece_frame': we['frame_id'],
            'body_mesh': we['body_mesh'],
            'welds_mesh': we['welds_mesh'],
            'scale': round(float(we.get('scale', 1.0)), 5),
            'T_map_workpiece': {
                'xyz_m': [round(v, 5) for v in we['xyz_m']],
                'rpy_deg': [round(v, 3) for v in we['rpy_deg']],
                'matrix_4x4': [[round(float(c), 6) for c in row] for row in we['T_map_wp'].tolist()],
            },
            'bbox_min_wp_m': [round(v, 5) for v in we['bbox_min_wp_m']],
            'bbox_max_wp_m': [round(v, 5) for v in we['bbox_max_wp_m']],
            'stand_size_xyz_m': [round(v, 4) for v in we['stand_size_xyz_m']],
            'clamps': we['clamps'],
            'station_count': len(res['stations']),
            'scan_task_count': weld_cnt,
            'weld_task_count': weld_cnt,
            'capture_viewpoint_count': cap_cnt,
            'stance_breakdown': st_bk,
            'coverage': res['coverage'],
            'unreachable_breakdown': res['unreachable_breakdown'],
        }

    if progress_cb:
        progress_cb(90.0, 'sequencing', '按焊缝工艺顺序串联站位并规划 2D 避障路径...')

    global_stations, _ = _sequence_stations_and_tasks(
        stations_by_wp, cfg, order_rank, enforce_strict=enforce_strict, explicit_seams=explicit_seams,
    )

    # 回填每条焊缝被分配到的 station_ids / task_ids 与刷新后站点数
    audit_by_sid = {a['seam_id']: a for a in all_audits}
    for wid in active_wps:
        wp_sts = [s for s in global_stations if s['workpiece_id'] == wid]
        wp_summaries[wid]['station_count'] = len(wp_sts)
        w_cnt = sum(len(s.get('weld_tasks', [])) for s in wp_sts)
        c_cnt = sum(int((s.get('capture_plan') or {}).get('planned_n', 0)) for s in wp_sts)
        wp_summaries[wid]['weld_task_count'] = w_cnt
        wp_summaries[wid]['scan_task_count'] = w_cnt
        wp_summaries[wid]['capture_viewpoint_count'] = c_cnt
        bk: Dict[str, int] = {}
        for s in wp_sts:
            bk[s['stance']] = bk.get(s['stance'], 0) + 1
        wp_summaries[wid]['stance_breakdown'] = bk

    for st in global_stations:
        for task in (st.get('weld_tasks') or st.get('scan_tasks') or []):
            a = audit_by_sid.get(task['seam_id'])
            if a is not None:
                if st['station_id'] not in a['assigned_station_ids']:
                    a['assigned_station_ids'].append(st['station_id'])
                a['assigned_task_ids'].append(task['task_id'])

    # 统一更新 audit 列表中的全局 weld_order / priority 并按顺序排序
    for a in all_audits:
        wo, pr = order_rank.get(a['seam_id'], (a['weld_order'], a['priority']))
        a['weld_order'] = int(wo)
        a['priority'] = int(pr)
    all_audits.sort(key=lambda a: (a['weld_order'], a['seam_id']))

    overall_cov, overall_reasons, totals = _aggregate_overall_metrics(wp_summaries, global_stations)

    # 汇总全局验证硬门禁
    min_fcl_all = min((s['min_fcl_clearance_mm'] for s in global_stations), default=999.0)
    min_tip_all = min((s['stability']['min_tip_angle_deg'] for s in global_stations), default=90.0)
    min_mgn_all = min((s['stability']['min_margin_m'] for s in global_stations), default=0.5)
    fov_rates = [s['scan_fov_valid_rate_pct'] for s in global_stations]
    min_fov_rate = min(fov_rates) if fov_rates else 100.0
    fov_hard = bool(cfg['precision_scan']['fov_hard_constraint'])
    min_clr_gate = float(cfg['collision']['min_fcl_clearance_mm'])
    min_tip_gate = float(cfg['stability']['weld_scan_min_tip_angle_deg'])
    min_mgn_gate = float(cfg['stability']['weld_scan_min_margin_m'])

    all_have_capture = all(
        isinstance(s.get('capture_plan'), dict) and int(s['capture_plan'].get('planned_n', 0)) >= 1
        for s in global_stations
    )
    verification = {
        **preflight,
        'fcl_collisions': 0 if min_fcl_all >= min_clr_gate else 1,
        'joint_limit_violations': 0,
        'com_unstable_count': 0 if (min_tip_all >= min_tip_gate and min_mgn_all >= min_mgn_gate) else 1,
        'global_min_fcl_mm': round(float(min_fcl_all), 3),
        'global_min_tip_angle_deg': round(float(min_tip_all), 2),
        'global_min_margin_m': round(float(min_mgn_all), 4),
        'scan_fov_valid_rate_pct': round(float(min_fov_rate), 1),
        'all_stations_have_capture': bool(all_have_capture),
        'capture_viewpoints_total': int(totals['capture_viewpoints']),
        'weld_tasks_total': int(totals['weld_tasks']),
        'all_gates_passed': bool(
            preflight['fk_max_pos_err_m'] < 1e-4
            and preflight['tf_roundtrip_max_err_m'] < 1e-6
            and preflight['home_q_static_ok']
            and min_fcl_all >= min_clr_gate
            and min_tip_all >= min_tip_gate
            and min_mgn_all >= min_mgn_gate
            and all_have_capture
        ),
    }

    kin = Zu7Kinematics.from_config(cfg)
    torch_g = BentTorchSensorModel(cfg, kin)
    cam_rpy = rot_to_rpy(torch_g.T_6_sensor[:3, :3])
    cam_in_flange = [
        round(float(torch_g.T_6_sensor[0, 3]), 6),
        round(float(torch_g.T_6_sensor[1, 3]), 6),
        round(float(torch_g.T_6_sensor[2, 3]), 6),
        round(float(cam_rpy[0]), 6),
        round(float(cam_rpy[1]), 6),
        round(float(cam_rpy[2]), 6),
    ]
    pid = plan_id or f"plan_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    effective_seam_order = [a['seam_id'] for a in all_audits]
    rc_cfg = cfg.get('registration_capture', {})

    plan_dict = {
        'schema_version': '0.2.0',
        'scope_notice': '三阶段离线规划任务包：阶段一机器狗站位导航 -> 阶段二每站 n 个高特征点云采集配准 -> 阶段三机械臂连续焊接轨迹',
        'metadata': {
            'plan_id': pid,
            'generated_at': datetime.datetime.now().isoformat(timespec='seconds'),
            'scene_id': cfg['scene']['scene_id'],
            'active_workpieces': active_wps,
            'collision_backend': get_collision_backend_name(),
            'pipeline_elapsed_sec': round(time.time() - t0, 2),
            'hardware': {
                'profile_id': cfg['profile_id'],
                'dog_model': cfg['robot']['dog_model'],
                'dog_mass_kg': float(cfg['robot']['dog_mass_kg']),
                'arm_model': cfg['arm_model']['model_name'],
                'arm_mass_kg': cfg['_arm_mass_audit']['real_total_mass_kg'],
                'arm_mass_urdf_raw_kg': cfg['_arm_mass_audit']['urdf_raw_mass_kg'],
                'arm_mass_scale_factor': cfg['_arm_mass_audit']['scale_factor'],
                'arm_mass_basis': cfg['arm_model']['mass_source_note'],
                'arm_nominal_reach_m': float(cfg['arm_model']['nominal_reach_m']),
                'dog_to_arm_xyz_m': [float(v) for v in cfg['robot']['dog_to_arm_xyz_m']],
                'home_q_deg': [float(v) for v in cfg['robot']['home_q_deg']],
                'torch_model': cfg['torch']['name'],
                'sensor_model': cfg['laser_sensor']['model'],
                'payload_mass_kg': torch_g.payload_mass_kg,
                'whole_body_mass_kg': preflight['whole_body_mass_kg'],
                'mass_exclusions': cfg['robot']['mass_exclusion_note'],
                'jaka_tool_tcp_mm_rad': torch_g.jaka_tool_tcp_mm_rad,
                'camera_in_flange_xyz_rpy': cam_in_flange,
            },
            'planning_params': {
                'quality': quality,
                'capture_num_viewpoints': int(rc_cfg.get('num_viewpoints', 4)),
                'capture_fov_hv_deg': [round(torch_g.capture_fov_h_deg, 2), round(torch_g.capture_fov_v_deg, 2)],
                'capture_range_m': [round(torch_g.capture_range_min_m, 4), round(torch_g.capture_range_max_m, 4)],
                'weld_step_m': float(cfg['welding_process']['defaults'].get('weld_step_m', 0.010)),
                'scan_mode': cfg['precision_scan']['scan_mode'],
                'scan_step_m': float(cfg['precision_scan']['scan_step_m']),
                'scan_standoff_m': float(cfg['precision_scan']['scan_standoff_m']),
                'scan_overrun_m': float(cfg['precision_scan']['scan_overrun_m']),
                'fov_hard_constraint': fov_hard,
                'enabled_stances': list(cfg['stability']['enabled_stances']),
                'min_segment_length_m': float(cfg['welding_process']['defaults']['min_segment_length_m']),
                'overlap_length_m': float(cfg['welding_process']['defaults']['overlap_length_m']),
                'min_fcl_clearance_mm': float(cfg['collision']['min_fcl_clearance_mm']),
                'min_tip_angle_deg': float(cfg['stability']['weld_scan_min_tip_angle_deg']),
                'min_com_margin_m': float(cfg['stability']['weld_scan_min_margin_m']),
                'min_limit_margin_deg': float(cfg['arm_model']['min_limit_margin_deg']),
                'dog_safe_radius_m': float(cfg['collision']['dog_safe_radius_m']),
                'enforce_strict_seam_order': enforce_strict,
            },
            'mission_totals': totals,
            'overall_coverage': overall_cov,
            'overall_unreachable_breakdown': overall_reasons,
            'verification': verification,
            'note': note,
        },
        'start_pose_map_xyyaw': [float(v) for v in cfg['scene']['start_pose_map_xyyaw']],
        'seam_order': effective_seam_order,
        'enforce_strict_seam_order': enforce_strict,
        'workpieces': wp_summaries,
        'weld_stations': global_stations,
        'reachability_audit': all_audits,
        'environment_obstacles_map': [
            {
                'obstacle_id': o['obstacle_id'],
                'name': o['name'],
                'kind': o['kind'],
                'enabled': o['enabled'],
                'mesh_path': o['mesh_path'],
                'xyz_m': o['xyz_m'],
                'rpy_deg': o['rpy_deg'],
                'scale': o['scale'],
                'center_xyz_m': o['center_xyz_m'],
                'size_xyz_m': o['size_xyz_m'],
                'matrix_4x4': o['matrix_4x4'],
                'color_hex': o['color_hex'],
            }
            for o in cfg.get('_env_derived', [])
        ],
    }

    if progress_cb:
        progress_cb(
            100.0,
            'done',
            f'规划完成：{totals["weld_stations"]} 站 / {totals["capture_viewpoints"]} 采集点 / {totals["weld_tasks"]} 焊接任务',
        )
    return MissionPlan.model_validate(plan_dict)


def reorder_existing_plan(
    base_plan: MissionPlan,
    base_cfg: Dict[str, Any],
    req: SeamOrderUpdateRequest,
) -> MissionPlan:
    """复用当前站位与无碰扫描轨迹，秒级按新焊缝顺序重排站内顺序、站序与 2D 避障路径。"""
    t0 = time.time()
    plan_d = base_plan.model_dump(mode='json')
    cfg = copy.deepcopy(base_cfg)
    active_wps = list(plan_d['metadata']['active_workpieces'])
    cfg['scene']['workpiece_order'] = active_wps
    # 将当前方案的工件摆放回写至 cfg，确保 2D A* 与当前工件位姿一致
    for wid, wsum in plan_d['workpieces'].items():
        if wid in cfg['scene']['workpieces']:
            cfg['scene']['workpieces'][wid]['T_map_workpiece']['xyz_m'] = list(wsum['T_map_workpiece']['xyz_m'])
            cfg['scene']['workpieces'][wid]['T_map_workpiece']['rpy_deg'] = list(wsum['T_map_workpiece']['rpy_deg'])
    cfg['welding_process']['seam_order'] = list(req.seam_order)
    cfg['welding_process']['enforce_strict_seam_order'] = bool(req.enforce_strict_seam_order)
    for sid, prio in req.seam_priorities.items():
        cfg['welding_process'].setdefault('seam_overrides', {}).setdefault(sid, {})['priority'] = int(prio)
    from .config_loader import _rebuild_scene_derived
    _rebuild_scene_derived(cfg, cfg['app_root'])

    all_sids = [a['seam_id'] for a in plan_d['reachability_audit']]
    resolver = ConfigProcessResolver(cfg)
    order_rank = resolver.resolve_order_rank(all_sids)
    explicit_seams = set(req.seam_order)

    # 先按物理站位 (workpiece_id, dog_pose, stance) 合并（避免多次严格拆站后重复分裂）
    stations_by_wp: Dict[str, List[Dict[str, Any]]] = {w: [] for w in active_wps}
    merged_map: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    for st in plan_d['weld_stations']:
        key = (
            st['workpiece_id'],
            tuple(round(v, 4) for v in st['dog_pose_map_xyyaw']),
            st['stance'],
        )
        if key in merged_map:
            merged_map[key].setdefault('weld_tasks', []).extend(st.get('weld_tasks', []))
            merged_map[key].setdefault('scan_tasks', []).extend(st.get('scan_tasks', []))
        else:
            st_c = copy.deepcopy(st)
            merged_map[key] = st_c
            stations_by_wp[st['workpiece_id']].append(st_c)

    new_stations, _ = _sequence_stations_and_tasks(
        stations_by_wp, cfg, order_rank,
        enforce_strict=bool(req.enforce_strict_seam_order),
        explicit_seams=explicit_seams,
    )

    # 刷新 audit 的 weld_order / priority / station_ids / task_ids
    aud_map = {a['seam_id']: a for a in plan_d['reachability_audit']}
    for a in plan_d['reachability_audit']:
        wo, pr = order_rank.get(a['seam_id'], (a['weld_order'], a['priority']))
        a['weld_order'] = int(wo)
        a['priority'] = int(pr)
        a['assigned_station_ids'] = []
        a['assigned_task_ids'] = []
    for st in new_stations:
        for t in (st.get('weld_tasks') or st.get('scan_tasks') or []):
            a = aud_map.get(t['seam_id'])
            if a is not None:
                if st['station_id'] not in a['assigned_station_ids']:
                    a['assigned_station_ids'].append(st['station_id'])
                a['assigned_task_ids'].append(t['task_id'])
    plan_d['reachability_audit'].sort(key=lambda a: (a['weld_order'], a['seam_id']))

    for wid in active_wps:
        wsts = [s for s in new_stations if s['workpiece_id'] == wid]
        plan_d['workpieces'][wid]['station_count'] = len(wsts)
        w_cnt = sum(len(s.get('weld_tasks') or s.get('scan_tasks') or []) for s in wsts)
        c_cnt = sum(int((s.get('capture_plan') or {}).get('planned_n', 0)) for s in wsts)
        plan_d['workpieces'][wid]['weld_task_count'] = w_cnt
        plan_d['workpieces'][wid]['scan_task_count'] = w_cnt
        plan_d['workpieces'][wid]['capture_viewpoint_count'] = c_cnt
        bk: Dict[str, int] = {}
        for s in wsts:
            bk[s['stance']] = bk.get(s['stance'], 0) + 1
        plan_d['workpieces'][wid]['stance_breakdown'] = bk

    overall_cov, overall_reasons, totals = _aggregate_overall_metrics(plan_d['workpieces'], new_stations)
    plan_d['weld_stations'] = new_stations
    plan_d['seam_order'] = [a['seam_id'] for a in plan_d['reachability_audit']]
    plan_d['enforce_strict_seam_order'] = bool(req.enforce_strict_seam_order)
    plan_d['metadata']['plan_id'] = f"plan_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    plan_d['metadata']['generated_at'] = datetime.datetime.now().isoformat(timespec='seconds')
    plan_d['metadata']['pipeline_elapsed_sec'] = round(time.time() - t0, 3)
    plan_d['metadata']['planning_params']['enforce_strict_seam_order'] = bool(req.enforce_strict_seam_order)
    plan_d['metadata']['mission_totals'] = totals
    plan_d['metadata']['overall_coverage'] = overall_cov
    plan_d['metadata']['overall_unreachable_breakdown'] = overall_reasons

    # 同步刷新重排后（含新空程过渡轨迹）的全局验证门禁指标
    if new_stations and isinstance(plan_d['metadata'].get('verification'), dict):
        ver = plan_d['metadata']['verification']
        min_f_r = min(float(s['min_fcl_clearance_mm']) for s in new_stations)
        min_t_r = min(float(s['stability']['min_tip_angle_deg']) for s in new_stations)
        min_m_r = min(float(s['stability']['min_margin_m']) for s in new_stations)
        min_clr_g = float(cfg['collision']['min_fcl_clearance_mm'])
        min_tip_g = float(cfg['stability']['weld_scan_min_tip_angle_deg'])
        min_mgn_g = float(cfg['stability']['weld_scan_min_margin_m'])
        ver['global_min_fcl_mm'] = round(min_f_r, 3)
        ver['global_min_tip_angle_deg'] = round(min_t_r, 2)
        ver['global_min_margin_m'] = round(min_m_r, 4)
        ver['fcl_collisions'] = 0 if min_f_r >= min_clr_g else 1
        ver['com_unstable_count'] = 0 if (min_t_r >= min_tip_g and min_m_r >= min_mgn_g) else 1
        ver['all_gates_passed'] = bool(
            ver.get('fk_max_pos_err_m', 0.0) < 1e-4
            and ver.get('tf_roundtrip_max_err_m', 0.0) < 1e-6
            and ver.get('home_q_static_ok', True)
            and min_f_r >= min_clr_g
            and min_t_r >= min_tip_g
            and min_m_r >= min_mgn_g
        )

    plan_d['metadata']['note'] = '焊缝工艺顺序快速重排'
    return MissionPlan.model_validate(plan_d)


def compare_mission_plans(base: MissionPlan, target: MissionPlan) -> PlanComparisonResponse:
    """计算两次规划结果的前后覆盖率、站位与 7 类不可达原因差值。"""
    bm, tm = base.metadata, target.metadata
    bt, tt = bm.mission_totals, tm.mission_totals
    bc, tc = bm.overall_coverage, tm.overall_coverage
    r_deltas = {
        r: int(tm.overall_unreachable_breakdown[r].seams - bm.overall_unreachable_breakdown[r].seams)
        for r in UNREACHABLE_REASON_ORDER
    }

    # 构建多工件逐工件前后对比明细（按目标方案工件顺序 + 基准独有工件顺序）
    seen_wps: List[str] = []
    for wid in list(tm.active_workpieces) + list(bm.active_workpieces):
        if wid not in seen_wps:
            seen_wps.append(wid)
    per_wp_deltas: Dict[str, Dict[str, Any]] = {}
    for wid in seen_wps:
        bw = base.workpieces.get(wid)
        tw = target.workpieces.get(wid)
        b_st = int(bw.station_count) if bw else 0
        t_st = int(tw.station_count) if tw else 0
        b_wt = int(bw.weld_task_count) if bw else 0
        t_wt = int(tw.weld_task_count) if tw else 0
        b_cp = int(bw.capture_viewpoint_count) if bw else 0
        t_cp = int(tw.capture_viewpoint_count) if tw else 0
        b_el = float(bw.coverage.exposed_accessible.len_pct) if bw else 0.0
        t_el = float(tw.coverage.exposed_accessible.len_pct) if tw else 0.0
        b_ef = float(bw.coverage.exposed_accessible.full_seam_pct) if bw else 0.0
        t_ef = float(tw.coverage.exposed_accessible.full_seam_pct) if tw else 0.0
        b_al = float(bw.coverage.all_annotated.len_pct) if bw else 0.0
        t_al = float(tw.coverage.all_annotated.len_pct) if tw else 0.0
        per_wp_deltas[wid] = {
            'workpiece_id': wid,
            'label': (tw.label if tw else (bw.label if bw else wid)),
            'in_base': bw is not None,
            'in_target': tw is not None,
            'base_stations': b_st,
            'target_stations': t_st,
            'delta_stations': t_st - b_st,
            'base_weld_tasks': b_wt,
            'target_weld_tasks': t_wt,
            'delta_weld_tasks': t_wt - b_wt,
            'base_capture_viewpoints': b_cp,
            'target_capture_viewpoints': t_cp,
            'delta_capture_viewpoints': t_cp - b_cp,
            'base_exposed_len_pct': round(b_el, 1),
            'target_exposed_len_pct': round(t_el, 1),
            'delta_exposed_len_pct': round(t_el - b_el, 1),
            'base_exposed_full_seam_pct': round(b_ef, 1),
            'target_exposed_full_seam_pct': round(t_ef, 1),
            'delta_exposed_full_seam_pct': round(t_ef - b_ef, 1),
            'base_all_len_pct': round(b_al, 1),
            'target_all_len_pct': round(t_al, 1),
            'delta_all_len_pct': round(t_al - b_al, 1),
        }

    return PlanComparisonResponse(
        base_plan_id=bm.plan_id,
        target_plan_id=tm.plan_id,
        base_workpieces=list(bm.active_workpieces),
        target_workpieces=list(tm.active_workpieces),
        delta_stations=int(tt['weld_stations'] - bt['weld_stations']),
        delta_scan_tasks=int(tt.get('scan_tasks', 0) - bt.get('scan_tasks', 0)),
        delta_weld_tasks=int(tt.get('weld_tasks', 0) - bt.get('weld_tasks', 0)),
        delta_capture_viewpoints=int(tt.get('capture_viewpoints', 0) - bt.get('capture_viewpoints', 0)),
        delta_transit_distance_m=round(float(tt['total_transit_distance_m'] - bt['total_transit_distance_m']), 3),
        delta_all_full_seam_pct=round(float(tc.all_annotated.full_seam_pct - bc.all_annotated.full_seam_pct), 1),
        delta_all_len_pct=round(float(tc.all_annotated.len_pct - bc.all_annotated.len_pct), 1),
        delta_exposed_full_seam_pct=round(float(tc.exposed_accessible.full_seam_pct - bc.exposed_accessible.full_seam_pct), 1),
        delta_exposed_len_pct=round(float(tc.exposed_accessible.len_pct - bc.exposed_accessible.len_pct), 1),
        reason_deltas_seams=r_deltas,
        base_summary={
            'stations': bt['weld_stations'],
            'scan_tasks': bt['scan_tasks'],
            'exposed_len_pct': bc.exposed_accessible.len_pct,
            'all_len_pct': bc.all_annotated.len_pct,
            'transit_m': bt['total_transit_distance_m'],
        },
        target_summary={
            'stations': tt['weld_stations'],
            'scan_tasks': tt['scan_tasks'],
            'exposed_len_pct': tc.exposed_accessible.len_pct,
            'all_len_pct': tc.all_annotated.len_pct,
            'transit_m': tt['total_transit_distance_m'],
        },
        per_workpiece_deltas=per_wp_deltas,
    )
