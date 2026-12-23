"""
================================================================================
文件：core/config_loader.py
用途：
  1. 合并加载 configs/hardware_q2b_zu7.yaml、configs/scene_p0b_e54.yaml 与
     configs/process_and_scan.yaml 三份独立配置文件；
  2. 若本地无真实私有 CAD 资产（例如刚从 Git 克隆的干净仓库），自动调用
     core.cad_manager.ensure_runtime_assets 生成脱敏几何占位模型，保证开箱即用；
  3. 将机械臂 URDF 原始质量按手册实机自重等比归一化；
  4. 统一推导所有工件（含动态上传、缩放与 6-DoF 调位）及环境障碍物（支持参数化障碍盒
     与上传的 3D 环境 CAD 网格）在 map 系的变换矩阵、2D 避障投影包围盒与绝对路径；
  5. 提供合并加载默认/自定义工件焊缝 JSON 的统一入口 load_merged_seams_raw(cfg)。
================================================================================
"""
import copy
import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

from shared.config_models import ReplanRequest
from .cad_manager import ensure_runtime_assets
from .interfaces import ProcessRuleResolver
from .nav2d import compute_oriented_obb_2d
from .transforms import inv_T, wp_pt_to_map, xyzrpy_to_T

# 仓库根目录（weld_planner_app/）
APP_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), '..'))


def resolve_app_path(rel_or_abs: str, app_root: Optional[str] = None) -> str:
    """将相对 weld_planner_app 根目录的路径解析为绝对路径。"""
    if not rel_or_abs:
        return ''
    if os.path.isabs(rel_or_abs):
        return rel_or_abs
    base = app_root or APP_ROOT
    return os.path.normpath(os.path.join(base, rel_or_abs))


def normalize_arm_link_masses(arm_cfg: Dict[str, Any]) -> Tuple[Dict[str, Tuple[float, np.ndarray]], float, float, float]:
    """将机械臂 URDF 原始失真连杆质量按比例归一化至手册实机总重。"""
    raw_links = arm_cfg['link_masses_urdf_raw']
    raw_total = float(sum(float(v['mass_kg']) for v in raw_links.values()))
    target_total = float(arm_cfg['real_total_mass_kg'])
    if raw_total <= 1e-9 or target_total <= 0.0:
        raise ValueError(f'无效的机械臂质量配置：raw_total={raw_total}, target_total={target_total}')
    scale = target_total / raw_total
    normalized = {
        lname: (float(info['mass_kg']) * scale, np.asarray(info['com_m'], dtype=np.float64))
        for lname, info in raw_links.items()
    }
    return normalized, raw_total, target_total, scale


def rebuild_arm_mass_audit(cfg: Dict[str, Any]) -> None:
    """按当前 arm_model.real_total_mass_kg 重新计算归一化连杆质量与审计摘要。"""
    norm_links, raw_m, target_m, scale = normalize_arm_link_masses(cfg['arm_model'])
    cfg['_arm_link_masses_norm'] = norm_links
    cfg['_arm_mass_audit'] = {
        'urdf_raw_mass_kg': round(raw_m, 4),
        'real_total_mass_kg': round(target_m, 4),
        'scale_factor': round(scale, 6),
    }


def _compute_transformed_aabb(
    bmin_local: np.ndarray,
    bmax_local: np.ndarray,
    T_map_local: np.ndarray,
    scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """计算局部 AABB 经缩放 scale 与刚体变换 T_map_local 后在 map 系下的外包 AABB。"""
    lo = np.asarray(bmin_local, dtype=np.float64) * float(scale)
    hi = np.asarray(bmax_local, dtype=np.float64) * float(scale)
    corners = np.array([
        [x, y, z]
        for x in (lo[0], hi[0])
        for y in (lo[1], hi[1])
        for z in (lo[2], hi[2])
    ], dtype=np.float64)
    corners_map = np.array([wp_pt_to_map(T_map_local, c) for c in corners], dtype=np.float64)
    return corners_map.min(axis=0), corners_map.max(axis=0)


def rebuild_scene_derived(cfg: Dict[str, Any], app_root: Optional[str] = None) -> None:
    """根据当前工件与环境障碍 CAD 配置重新推导全部 map 系矩阵、2D 避障框与随动压块。"""
    root = app_root or cfg.get('app_root', APP_ROOT)
    scene = cfg['scene']
    derived: Dict[str, Dict[str, Any]] = {}

    for wid, wp_cfg in scene['workpieces'].items():
        t_cfg = wp_cfg['T_map_workpiece']
        xyz = [float(v) for v in t_cfg['xyz_m']]
        rpy_deg = [float(v) for v in t_cfg['rpy_deg']]
        rpy_rad = [math.radians(v) for v in rpy_deg]
        scale = float(wp_cfg.get('scale', 1.0))
        T_map_wp = xyzrpy_to_T(xyz, rpy_rad)
        T_wp_map = inv_T(T_map_wp)

        bmin = np.asarray(wp_cfg['bbox_min_m'], dtype=np.float64)
        bmax = np.asarray(wp_cfg['bbox_max_m'], dtype=np.float64)
        cmin_m, cmax_m = _compute_transformed_aabb(bmin, bmax, T_map_wp, scale=scale)
        wp_box = (float(cmin_m[0]), float(cmax_m[0]), float(cmin_m[1]), float(cmax_m[1]))
        wp_obb, z_bounds_map = compute_oriented_obb_2d(bmin, bmax, T_map_wp, scale=scale)

        # 可选内缩工装支撑台（默认关闭；如需工作台可在配置启用或作为环境障碍自由添加）
        wp_bottom_z = max(0.05, float(cmin_m[2]))
        enable_stand = bool(wp_cfg.get('enable_workstand', False))
        stand_xy = [float(v) * scale for v in wp_cfg.get('stand_footprint_xy_m', [0.0, 0.0])]
        if enable_stand and stand_xy[0] > 1e-3 and stand_xy[1] > 1e-3:
            stand_h = max(0.05, wp_bottom_z)
            stand_box = (
                float(xyz[0] - 0.5 * stand_xy[0]), float(xyz[0] + 0.5 * stand_xy[0]),
                float(xyz[1] - 0.5 * stand_xy[1]), float(xyz[1] + 0.5 * stand_xy[1]),
            )
            stand_obb = (float(xyz[0]), float(xyz[1]), float(wp_obb[2]), 0.5 * stand_xy[0], 0.5 * stand_xy[1])
            stand_size_xyz = [stand_xy[0], stand_xy[1], stand_h]
        else:
            stand_box = None
            stand_obb = None
            stand_size_xyz = [0.0, 0.0, 0.0]

        # 将定义在 workpiece_frame 的压块同步缩放并变换至 map 系（随工件调姿自动联动）
        clamps_derived = []
        for cl in wp_cfg.get('clamps_in_workpiece_frame', []):
            c_wp = [float(v) * scale for v in cl['center_xyz_m']]
            c_map = wp_pt_to_map(T_map_wp, c_wp).tolist()
            clamps_derived.append({
                'name': cl['name'],
                'workpiece_id': wid,
                'center_wp_m': c_wp,
                'center_map_m': [float(v) for v in c_map],
                'size_xyz_m': [float(v) * scale for v in cl['size_xyz_m']],
            })

        body_rel = wp_cfg['body_mesh']
        welds_rel = wp_cfg.get('welds_mesh', '')
        seams_rel = wp_cfg.get('seams_file', '')
        derived[wid] = {
            'id': wid,
            'label': wp_cfg.get('label', wid),
            'frame_id': wp_cfg.get('frame_id', wid),
            'body_mesh': body_rel,
            'welds_mesh': welds_rel,
            'seams_file': seams_rel,
            'body_mesh_abs': resolve_app_path(body_rel, root),
            'welds_mesh_abs': resolve_app_path(welds_rel, root) if welds_rel else '',
            'seams_file_abs': resolve_app_path(seams_rel, root) if seams_rel else '',
            'scale': scale,
            'xyz_m': xyz,
            'rpy_deg': rpy_deg,
            'rpy_rad': rpy_rad,
            'T_map_wp': T_map_wp,
            'T_wp_map': T_wp_map,
            'bbox_min_wp_m': [float(v * scale) for v in bmin],
            'bbox_max_wp_m': [float(v * scale) for v in bmax],
            'wp_box': wp_box,
            'wp_obb': wp_obb,
            'z_bounds_map': z_bounds_map,
            'enable_workstand': enable_stand,
            'stand_box': stand_box,
            'stand_obb': stand_obb,
            'stand_size_xyz_m': stand_size_xyz,
            'wp_z': wp_bottom_z,
            'clamps': clamps_derived,
        }
    cfg['_wp_derived'] = derived

    # 推导环境/工装障碍物（兼容传统 box 盒体与上传的 3D CAD mesh）
    env_derived: List[Dict[str, Any]] = []
    for idx, obs in enumerate(scene.get('environment_obstacles_map', []) or []):
        oid = str(obs.get('obstacle_id') or obs.get('id') or f'env_obs_{idx + 1:02d}')
        obs['obstacle_id'] = oid
        kind = str(obs.get('kind') or ('mesh' if obs.get('mesh_path') else 'box'))
        obs['kind'] = kind
        enabled = bool(obs.get('enabled', True))
        obs['enabled'] = enabled
        rpy_deg = [float(v) for v in obs.get('rpy_deg', [0.0, 0.0, 0.0])]
        rpy_rad = [math.radians(v) for v in rpy_deg]
        color_hex = str(obs.get('color_hex', '#64748b'))

        if kind == 'mesh':
            xyz = [float(v) for v in obs.get('xyz_m', obs.get('center_xyz_m', [0.0, 0.0, 0.0]))]
            scale = float(obs.get('scale', 1.0))
            T_map_obs = xyzrpy_to_T(xyz, rpy_rad)
            bmin_l = np.asarray(obs.get('bbox_min_local_m', [-0.2, -0.2, 0.0]), dtype=np.float64)
            bmax_l = np.asarray(obs.get('bbox_max_local_m', [0.2, 0.2, 0.8]), dtype=np.float64)
            cmin, cmax = _compute_transformed_aabb(bmin_l, bmax_l, T_map_obs, scale=scale)
            obb_2d, z_b = compute_oriented_obb_2d(bmin_l, bmax_l, T_map_obs, scale=scale)
            mesh_rel = str(obs.get('mesh_path', ''))
            env_derived.append({
                'obstacle_id': oid,
                'name': str(obs.get('name', oid)),
                'kind': 'mesh',
                'enabled': enabled,
                'mesh_path': mesh_rel,
                'mesh_path_abs': resolve_app_path(mesh_rel, root),
                'xyz_m': xyz,
                'rpy_deg': rpy_deg,
                'scale': scale,
                'T_map_obs': T_map_obs,
                'matrix_4x4': [[round(float(c), 6) for c in row] for row in T_map_obs.tolist()],
                'bbox_min_local_m': [float(v) for v in bmin_l],
                'bbox_max_local_m': [float(v) for v in bmax_l],
                'center_xyz_m': [round(float(0.5 * (cmin[i] + cmax[i])), 5) for i in range(3)],
                'size_xyz_m': [round(float(max(0.02, cmax[i] - cmin[i])), 5) for i in range(3)],
                'aabb_2d': (float(cmin[0]), float(cmax[0]), float(cmin[1]), float(cmax[1])),
                'obb_2d': obb_2d,
                'z_bounds_map': z_b,
                'color_hex': color_hex,
            })
        else:
            xyz = [float(v) for v in obs.get('center_xyz_m', obs.get('xyz_m', [0.0, 0.0, 0.5]))]
            sz = [float(v) for v in obs.get('size_xyz_m', [0.4, 0.4, 1.0])]
            T_map_obs = xyzrpy_to_T(xyz, rpy_rad)
            half = 0.5 * np.asarray(sz, dtype=np.float64)
            cmin, cmax = _compute_transformed_aabb(-half, +half, T_map_obs, scale=1.0)
            obb_2d, z_b = compute_oriented_obb_2d(-half, +half, T_map_obs, scale=1.0)
            env_derived.append({
                'obstacle_id': oid,
                'name': str(obs.get('name', oid)),
                'kind': 'box',
                'enabled': enabled,
                'mesh_path': '',
                'mesh_path_abs': '',
                'xyz_m': xyz,
                'center_xyz_m': xyz,
                'size_xyz_m': sz,
                'rpy_deg': rpy_deg,
                'scale': 1.0,
                'T_map_obs': T_map_obs,
                'matrix_4x4': [[round(float(c), 6) for c in row] for row in T_map_obs.tolist()],
                'aabb_2d': (float(cmin[0]), float(cmax[0]), float(cmin[1]), float(cmax[1])),
                'obb_2d': obb_2d,
                'z_bounds_map': z_b,
                'color_hex': color_hex,
            })
    cfg['_env_derived'] = env_derived


# 向后兼容别名
_rebuild_scene_derived = rebuild_scene_derived


def load_merged_seams_raw(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """合并加载场景主 seams_file 与各自定义上传工件独立 seams_file（支持工件缩放联动）。"""
    root = cfg.get('app_root', APP_ROOT)
    by_wid: Dict[str, List[Dict[str, Any]]] = {}

    master_rel = cfg['scene'].get('seams_file', '')
    master_abs = resolve_app_path(master_rel, root) if master_rel else ''
    if master_abs and os.path.isfile(master_abs):
        with open(master_abs, 'r', encoding='utf-8') as f:
            raw = json.load(f)
        wps = raw.get('workpieces', [])
        if isinstance(wps, dict):
            for k, v in wps.items():
                by_wid[k] = list(v.get('seams', []))
        elif isinstance(wps, list):
            for item in wps:
                if item.get('id'):
                    by_wid[str(item['id'])] = list(item.get('seams', []))

    # 按各工件独立的 seams_file 覆写，并应用工件 scale 缩放
    out_wps: List[Dict[str, Any]] = []
    for wid, wp_cfg in cfg['scene']['workpieces'].items():
        seams_list: List[Dict[str, Any]] = []
        per_rel = wp_cfg.get('seams_file', '')
        per_abs = resolve_app_path(per_rel, root) if per_rel else ''
        if per_abs and os.path.isfile(per_abs):
            with open(per_abs, 'r', encoding='utf-8') as f:
                sdata = json.load(f)
            if isinstance(sdata, dict) and isinstance(sdata.get('seams'), list):
                seams_list = list(sdata['seams'])
            elif isinstance(sdata, dict) and isinstance(sdata.get('workpieces'), list):
                matched = [w for w in sdata['workpieces'] if w.get('id') == wid]
                seams_list = list(matched[0]['seams']) if matched else (list(sdata['workpieces'][0]['seams']) if sdata['workpieces'] else [])
            elif isinstance(sdata, dict) and isinstance(sdata.get('workpieces'), dict):
                seams_list = list(sdata['workpieces'].get(wid, {}).get('seams', []))
        elif wid in by_wid:
            seams_list = copy.deepcopy(by_wid[wid])

        scale = float(wp_cfg.get('scale', 1.0))
        if abs(scale - 1.0) > 1e-9:
            scaled_seams = []
            for s in seams_list:
                sc = copy.deepcopy(s)
                pk = 'points' if 'points' in sc else 'pts_local'
                if pk in sc:
                    sc[pk] = [[float(c) * scale for c in pt] for pt in sc[pk]]
                scaled_seams.append(sc)
            seams_list = scaled_seams

        out_wps.append({'id': wid, 'seams': seams_list})

    return {'workpieces': out_wps}


def load_app_config(
    hardware_path: Optional[str] = None,
    scene_path: Optional[str] = None,
    process_path: Optional[str] = None,
    app_root: Optional[str] = None,
    allow_synthetic_fallback: bool = True,
) -> Dict[str, Any]:
    """加载并合并硬件、场景、扫描与工艺 3 份 YAML，自动完成缺失资产脱敏回退与质量归一化。"""
    root = app_root or APP_ROOT
    hw_p = resolve_app_path(hardware_path or 'configs/hardware_q2b_zu7.yaml', root)
    sc_p = resolve_app_path(scene_path or 'configs/scene_p0b_e54.yaml', root)
    pr_p = resolve_app_path(process_path or 'configs/process_and_scan.yaml', root)

    with open(hw_p, 'r', encoding='utf-8') as f:
        hw = yaml.safe_load(f)
    with open(sc_p, 'r', encoding='utf-8') as f:
        sc = yaml.safe_load(f)
    with open(pr_p, 'r', encoding='utf-8') as f:
        pr = yaml.safe_load(f)

    cfg: Dict[str, Any] = {
        'app_root': root,
        'config_files': {
            'hardware': os.path.relpath(hw_p, root).replace('\\', '/'),
            'scene': os.path.relpath(sc_p, root).replace('\\', '/'),
            'process': os.path.relpath(pr_p, root).replace('\\', '/'),
        },
        'profile_id': hw.get('profile_id', 'q2b_zu7_bent35_ilpf170'),
        'robot': hw['robot'],
        'arm_model': hw['arm_model'],
        'torch': hw['torch'],
        'laser_sensor': hw['laser_sensor'],
        'stability': hw['stability'],
        'collision': hw['collision'],
        'scene': sc,
        'registration_capture': pr.get('registration_capture', {
            'num_viewpoints': 4,
            'surface_sample_count': 1000,
            'local_roi_radius_m': 0.90,
            'feature_weight': 0.45,
            'min_view_angle_deg': 15.0,
            'dwell_sec_per_view': 0.60,
        }),
        'precision_scan': pr['precision_scan'],
        'welding_process': pr['welding_process'],
        'planner': pr['planner'],
        # 动态可替换硬件自定义 CAD 槽位（默认空，使用标准模型；上传后即生效）
        'hardware_custom_cad': {
            'dog': {'mesh_path': '', 'xyz_m': [0.0, 0.0, 0.0], 'rpy_deg': [0.0, 0.0, 0.0], 'scale': 1.0},
            'arm': {'mesh_path': '', 'urdf_path': '', 'xyz_m': [0.0, 0.0, 0.0], 'rpy_deg': [0.0, 0.0, 0.0], 'scale': 1.0},
            'torch': {'mesh_path': '', 'xyz_m': [0.0, 0.0, 0.0], 'rpy_deg': [0.0, 0.0, 0.0], 'scale': 1.0},
            'sensor': {'mesh_path': '', 'xyz_m': [0.0, 0.0, 0.0], 'rpy_deg': [0.0, 0.0, 0.0], 'scale': 1.0},
        },
    }

    if allow_synthetic_fallback:
        cfg['_asset_mode'] = ensure_runtime_assets(cfg, root)
    else:
        cfg['_asset_mode'] = 'local_real'
        cfg['_hardware_mesh_dirs'] = {'q2b_dir': 'assets/meshes/q2b', 'arm_dir': 'assets/meshes/jaka_zu7'}

    rebuild_arm_mass_audit(cfg)
    rebuild_scene_derived(cfg, root)
    return cfg


def apply_replan_overrides(base_cfg: Dict[str, Any], req: ReplanRequest) -> Dict[str, Any]:
    """将客户端/API 传入的 ReplanRequest 无副作用地叠加到配置副本上。"""
    cfg = copy.deepcopy(base_cfg)
    scene = cfg['scene']
    available = list(scene['workpieces'].keys())

    # 1. 单工件或多工件选择（保留用户指定的执行顺序）
    if req.active_workpieces:
        invalid = [w for w in req.active_workpieces if w not in available]
        if invalid:
            raise ValueError(f'未知工件 ID: {invalid}，可用工件: {available}')
        dedup: List[str] = []
        for w in req.active_workpieces:
            if w not in dedup:
                dedup.append(w)
        scene['workpiece_order'] = dedup

    # 2. 工件摆放位置/高度/角度/缩放覆写
    for wid, ov in req.workpiece_overrides.items():
        if wid not in scene['workpieces']:
            continue
        t_cfg = scene['workpieces'][wid]['T_map_workpiece']
        xyz = [float(v) for v in t_cfg['xyz_m']]
        rpy = [float(v) for v in t_cfg['rpy_deg']]
        if ov.xyz_m is not None:
            xyz = [float(v) for v in ov.xyz_m]
        if ov.xy_offset_m is not None:
            xyz[0] += float(ov.xy_offset_m[0])
            xyz[1] += float(ov.xy_offset_m[1])
        if ov.z_offset_m is not None:
            xyz[2] += float(ov.z_offset_m)
        if ov.rpy_deg is not None:
            rpy = [float(v) for v in ov.rpy_deg]
        if ov.scale is not None:
            scene['workpieces'][wid]['scale'] = float(ov.scale)
        xyz[2] = max(0.05, min(1.50, xyz[2]))
        t_cfg['xyz_m'] = xyz
        t_cfg['rpy_deg'] = rpy

    # 3. 阶段二每站采集点位数 n 与扫描/视野约束覆写
    rc = cfg.setdefault('registration_capture', {
        'num_viewpoints': 4,
        'surface_sample_count': 1000,
        'local_roi_radius_m': 0.90,
        'feature_weight': 0.45,
        'min_view_angle_deg': 15.0,
        'dwell_sec_per_view': 0.60,
    })
    if req.capture_num_viewpoints is not None:
        rc['num_viewpoints'] = max(1, min(12, int(req.capture_num_viewpoints)))
    ps = cfg['precision_scan']
    if req.fov_hard_constraint is not None:
        ps['fov_hard_constraint'] = bool(req.fov_hard_constraint)
    if req.scan_mode is not None:
        ps['scan_mode'] = req.scan_mode.value
    if req.scan_step_m is not None:
        ps['scan_step_m'] = float(req.scan_step_m)
    if req.scan_standoff_m is not None:
        ps['scan_standoff_m'] = float(req.scan_standoff_m)

    # 4. 机器狗站姿组合与安全裕度门禁覆写
    if req.enabled_stances:
        cfg['stability']['enabled_stances'] = list(req.enabled_stances)
    if getattr(req, 'min_fcl_clearance_mm', None) is not None:
        cfg['collision']['min_fcl_clearance_mm'] = float(req.min_fcl_clearance_mm)
    if getattr(req, 'dog_safe_radius_m', None) is not None:
        cfg['collision']['dog_safe_radius_m'] = float(req.dog_safe_radius_m)
    if getattr(req, 'min_tip_angle_deg', None) is not None:
        v_tip = float(req.min_tip_angle_deg)
        cfg['stability']['weld_scan_min_tip_angle_deg'] = v_tip
        cfg['stability']['hud_warn_tip_angle_deg'] = max(v_tip + 2.0, float(cfg['stability'].get('hud_warn_tip_angle_deg', 21.0)))
    if getattr(req, 'min_com_margin_m', None) is not None:
        v_mgn = float(req.min_com_margin_m)
        cfg['stability']['weld_scan_min_margin_m'] = v_mgn
        cfg['stability']['hud_warn_margin_m'] = max(v_mgn + 0.03, float(cfg['stability'].get('hud_warn_margin_m', 0.11)))
    if getattr(req, 'min_limit_margin_deg', None) is not None:
        cfg['arm_model']['min_limit_margin_deg'] = float(req.min_limit_margin_deg)

    # 5. 焊接工艺分段、焊接轨迹步距与焊缝顺序覆写
    wp_proc = cfg['welding_process']
    if req.weld_step_m is not None:
        wp_proc['defaults']['weld_step_m'] = float(req.weld_step_m)
    if req.min_segment_length_m is not None:
        wp_proc['defaults']['min_segment_length_m'] = float(req.min_segment_length_m)
    if req.overlap_length_m is not None:
        wp_proc['defaults']['overlap_length_m'] = float(req.overlap_length_m)
    if req.seam_order is not None:
        wp_proc['seam_order'] = list(req.seam_order)
    if req.enforce_strict_seam_order is not None:
        wp_proc['enforce_strict_seam_order'] = bool(req.enforce_strict_seam_order)
    if req.seam_priorities:
        ov_map = wp_proc.setdefault('seam_overrides', {})
        for sid, prio in req.seam_priorities.items():
            ov_map.setdefault(sid, {})['priority'] = int(prio)

    rebuild_arm_mass_audit(cfg)
    rebuild_scene_derived(cfg, cfg['app_root'])
    return cfg


class ConfigProcessResolver(ProcessRuleResolver):
    """基于 YAML 配置的默认工艺规则与焊缝先后顺序解析器。"""

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg

    def resolve_for_seam(self, seam_id: str) -> Dict[str, Any]:
        """按 defaults + seam_overrides[seam_id] 合并并裁剪候选工艺窗口。"""
        wp_cfg = self.cfg['welding_process']
        proc = copy.deepcopy(wp_cfg['defaults'])
        overrides = wp_cfg.get('seam_overrides') or {}
        if seam_id in overrides and isinstance(overrides[seam_id], dict):
            proc.update(overrides[seam_id])

        wa_lo, wa_hi = [float(v) for v in proc.get('work_angle_range_deg', [-25.0, 25.0])]
        wa_cands = [float(a) for a in proc['work_angle_deg_candidates'] if wa_lo - 1e-6 <= float(a) <= wa_hi + 1e-6]
        if wa_cands:
            proc['work_angle_deg_candidates'] = wa_cands
        wa_fine = [
            float(a) for a in proc.get('work_angle_deg_fine_candidates', [20.0, -20.0])
            if wa_lo - 1e-6 <= float(a) <= wa_hi + 1e-6 and float(a) not in proc['work_angle_deg_candidates']
        ]
        proc['work_angle_deg_fine_candidates'] = wa_fine

        if proc.get('roll_angle_range_deg') is not None:
            r_lo, r_hi = [float(v) for v in proc['roll_angle_range_deg']]
            r_cands = [float(r) for r in proc['roll_deg_candidates'] if r_lo - 1e-6 <= float(r) <= r_hi + 1e-6]
            if r_cands:
                proc['roll_deg_candidates'] = r_cands
            r_fine = [
                float(r) for r in proc.get('roll_deg_fine_candidates', [30.0, -30.0, 60.0, -60.0, 120.0, -120.0, 150.0, -150.0])
                if r_lo - 1e-6 <= float(r) <= r_hi + 1e-6 and float(r) not in proc['roll_deg_candidates']
            ]
            proc['roll_deg_fine_candidates'] = r_fine
        else:
            proc['roll_deg_fine_candidates'] = [
                float(r) for r in proc.get('roll_deg_fine_candidates', [30.0, -30.0, 60.0, -60.0, 120.0, -120.0, 150.0, -150.0])
                if float(r) not in proc['roll_deg_candidates']
            ]

        tr_lo, tr_hi = [float(v) for v in proc.get('travel_angle_range_deg', [-15.0, 15.0])]
        base_tr = float(proc.get('travel_angle_deg', 0.0))
        proc['travel_angle_deg_fine_candidates'] = [
            float(t) for t in proc.get('travel_angle_deg_fine_candidates', [8.0, -8.0])
            if tr_lo - 1e-6 <= float(t) <= tr_hi + 1e-6 and abs(float(t) - base_tr) > 1e-6
        ]

        so_lo, so_hi = [float(v) for v in proc.get('wire_stickout_range_m', [0.008, 0.015])]
        proc['wire_stickout_m'] = max(so_lo, min(so_hi, float(proc['wire_stickout_m'])))
        return proc

    def resolve_order_rank(self, seam_ids: List[str]) -> Dict[str, Tuple[int, int]]:
        """综合 seam_order 与 seam_overrides.priority 生成每条焊缝的 (weld_order_1based, priority)。"""
        wp_cfg = self.cfg['welding_process']
        explicit_order: List[str] = list(wp_cfg.get('seam_order') or [])
        explicit_pos = {sid: idx for idx, sid in enumerate(explicit_order)}
        overrides = wp_cfg.get('seam_overrides') or {}
        default_prio = int(wp_cfg['defaults'].get('priority', 100))

        decorated = []
        for raw_idx, sid in enumerate(seam_ids):
            ov_prio = overrides.get(sid, {}).get('priority') if isinstance(overrides.get(sid), dict) else None
            if sid in explicit_pos:
                key = (0, explicit_pos[sid], raw_idx)
                eff_prio = int(ov_prio) if ov_prio is not None else (explicit_pos[sid] + 1)
            else:
                eff_prio = int(ov_prio) if ov_prio is not None else default_prio
                key = (1, eff_prio, raw_idx)
            decorated.append((key, sid, eff_prio))

        decorated.sort(key=lambda x: x[0])
        result: Dict[str, Tuple[int, int]] = {}
        for rank_idx, (_, sid, eff_prio) in enumerate(decorated, start=1):
            result[sid] = (rank_idx, eff_prio)
        return result
