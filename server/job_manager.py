"""
================================================================================
文件：server/job_manager.py
用途：管理服务端规划配置、动态工作区 CAD 资产（硬件/工件/环境上传替换与 6-DoF 调位）、
      任务包内存缓存、异步多核重算队列与焊缝顺序秒级重排。
================================================================================
"""
import copy
import json
import math
import os
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

from core.cad_manager import (
    generate_auto_seams_for_workpiece,
    import_cad_bytes,
    import_seams_json_bytes,
    sanitize_id,
)
from core.config_loader import (
    APP_ROOT,
    load_app_config,
    load_merged_seams_raw,
    rebuild_arm_mass_audit,
    rebuild_scene_derived,
    resolve_app_path,
)
from core.dual_reach_planner import get_workpiece_seams_raw
from core.nav2d import detect_scene_layout_warnings
from core.pipeline import compare_mission_plans, reorder_existing_plan, run_mission_pipeline
from shared.config_models import (
    CadUploadResult,
    EnvironmentObstacleCreateBox,
    EnvironmentObstacleTransformUpdate,
    HardwareTransformUpdate,
    JobStatusResponse,
    PlanComparisonResponse,
    ReplanRequest,
    SeamOrderUpdateRequest,
    WorkpieceTransformUpdate,
)
from shared.enums import JobState
from shared.mission_models import MissionPlan


class PlanningJobManager:
    """线程安全的离线规划状态仓库、动态场景 CAD 资产管理器与异步任务调度器。"""

    def __init__(self, app_root: Optional[str] = None, plan_cache_path: Optional[str] = None):
        self.app_root = app_root or APP_ROOT
        self.base_cfg = load_app_config(app_root=self.app_root)
        self.plan_cache_path = resolve_app_path(
            plan_cache_path or 'configs/default_mission_plan_zu7.json',
            self.app_root,
        )
        self._lock = threading.RLock()
        self.plans: Dict[str, MissionPlan] = {}
        self.plan_order: List[str] = []
        self.current_plan_id: Optional[str] = None
        self.jobs: Dict[str, JobStatusResponse] = {}
        self._load_cached_baseline()

    def _load_cached_baseline(self) -> None:
        """若预置基线任务包存在且工件与当前运行资产一致，则冷启动自动秒级加载。"""
        if os.path.isfile(self.plan_cache_path):
            try:
                with open(self.plan_cache_path, 'r', encoding='utf-8') as f:
                    raw = json.load(f)
                plan = MissionPlan.model_validate(raw)
                avail_wps = set(self.base_cfg['scene']['workpieces'].keys())
                if set(plan.metadata.active_workpieces).issubset(avail_wps):
                    self._register_plan(plan, make_current=True)
            except Exception as exc:
                print(f'[WARN] 预置基线任务包加载失败（{self.plan_cache_path}）: {exc}')

    def _register_plan(self, plan: MissionPlan, make_current: bool = True) -> None:
        with self._lock:
            pid = plan.metadata.plan_id
            self.plans[pid] = plan
            if pid not in self.plan_order:
                self.plan_order.append(pid)
            if make_current:
                self.current_plan_id = pid

    def get_plan(self, plan_id: Optional[str] = None) -> Optional[MissionPlan]:
        """按 plan_id 返回缓存方案；plan_id 为空时返回当前最新方案。"""
        with self._lock:
            pid = plan_id or self.current_plan_id
            if not pid:
                return None
            return self.plans.get(pid)

    def list_plans_summary(self) -> List[Dict[str, Any]]:
        """返回历史规划方案精简摘要列表（供客户端对比下拉框使用）。"""
        with self._lock:
            out = []
            for pid in reversed(self.plan_order):
                p = self.plans[pid]
                m = p.metadata
                out.append({
                    'plan_id': m.plan_id,
                    'generated_at': m.generated_at,
                    'active_workpieces': m.active_workpieces,
                    'stations': m.mission_totals.get('weld_stations', 0),
                    'capture_viewpoints': m.mission_totals.get('capture_viewpoints', 0),
                    'weld_tasks': m.mission_totals.get('weld_tasks', 0),
                    'scan_tasks': m.mission_totals.get('scan_tasks', 0),
                    'exposed_len_pct': m.overall_coverage.exposed_accessible.len_pct,
                    'all_len_pct': m.overall_coverage.all_annotated.len_pct,
                    'fov_hard_constraint': m.planning_params.get('fov_hard_constraint', True),
                    'enabled_stances': m.planning_params.get('enabled_stances', []),
                    'note': m.note,
                    'is_current': pid == self.current_plan_id,
                })
            return out

    def active_job_count(self) -> int:
        with self._lock:
            return sum(1 for j in self.jobs.values() if j.state in (JobState.QUEUED, JobState.RUNNING))

    def get_job(self, job_id: str) -> Optional[JobStatusResponse]:
        with self._lock:
            j = self.jobs.get(job_id)
            return j.model_copy(deep=True) if j is not None else None

    # ==========================================================================
    # 动态工作区：硬件 / 工件 / 环境 CAD 上传替换与 6-DoF 实时调位
    # ==========================================================================

    def get_workspace_state(self) -> Dict[str, Any]:
        """返回前端可编辑的完整工作区 CAD 资产、外参、多工件顺序、6-DoF 位姿与布局碰撞预警。"""
        with self._lock:
            cfg = self.base_cfg
            active_order = list(cfg['scene'].get('workpiece_order', []))
            active_set = set(active_order)
            # 严格按当前多工件作业顺序输出（启用工件按 workpiece_order 在前，未启用工件在后）
            ordered_wids = [w for w in active_order if w in cfg['scene']['workpieces']]
            for wid in cfg['scene']['workpieces'].keys():
                if wid not in ordered_wids:
                    ordered_wids.append(wid)

            seams_raw = load_merged_seams_raw(cfg)
            wp_items = []
            for ord_i, wid in enumerate(ordered_wids, start=1):
                wp_cfg = cfg['scene']['workpieces'][wid]
                we = cfg['_wp_derived'][wid]
                seams_preview_wp = []
                try:
                    raw_seams = get_workpiece_seams_raw(seams_raw, wid)
                    scnt = len(raw_seams)
                    # 返回 workpiece_frame 局部焊缝折线（供 3D 视窗随工件实时 6-DoF 同步移动）
                    inv_scale = 1.0 / float(we['scale']) if abs(float(we['scale'])) > 1e-9 else 1.0
                    for s in raw_seams:
                        pts_raw = s.get('points') if 'points' in s else s.get('pts_local', [])
                        if len(pts_raw) >= 2:
                            seams_preview_wp.append({
                                'seam_id': str(s.get('name') or s.get('id') or ''),
                                'pts_wp_m': [[round(float(c) * inv_scale, 5) for c in p[:3]] for p in pts_raw],
                            })
                except Exception:
                    scnt = 0
                wp_items.append({
                    'order_index': ord_i,
                    'workpiece_id': wid,
                    'label': we['label'],
                    'enabled': wid in active_set,
                    'body_mesh': we['body_mesh'],
                    'welds_mesh': we['welds_mesh'],
                    'seams_file': we['seams_file'] or cfg['scene'].get('seams_file', ''),
                    'seam_count': scnt,
                    'seams_preview_wp': seams_preview_wp,
                    'xyz_m': [round(float(v), 5) for v in we['xyz_m']],
                    'rpy_deg': [round(float(v), 3) for v in we['rpy_deg']],
                    'scale': round(float(we['scale']), 5),
                    'bbox_min_wp_m': [round(float(v), 5) for v in we['bbox_min_wp_m']],
                    'bbox_max_wp_m': [round(float(v), 5) for v in we['bbox_max_wp_m']],
                    'wp_obb': [round(float(v), 5) for v in we['wp_obb']],
                    'z_bounds_map': [round(float(v), 5) for v in we['z_bounds_map']],
                    'enable_workstand': bool(we.get('enable_workstand', False)),
                    'stand_footprint_xy_m': [round(float(v), 4) for v in wp_cfg.get('stand_footprint_xy_m', [0.0, 0.0])],
                    'stand_size_xyz_m': [round(float(v), 4) for v in we['stand_size_xyz_m']],
                    'clamps': we['clamps'],
                })

            env_items = [
                {
                    'obstacle_id': o['obstacle_id'],
                    'name': o['name'],
                    'kind': o['kind'],
                    'enabled': o['enabled'],
                    'mesh_path': o['mesh_path'],
                    'xyz_m': [round(float(v), 5) for v in o['xyz_m']],
                    'rpy_deg': [round(float(v), 3) for v in o['rpy_deg']],
                    'scale': round(float(o['scale']), 5),
                    'center_xyz_m': [round(float(v), 5) for v in o['center_xyz_m']],
                    'size_xyz_m': [round(float(v), 5) for v in o['size_xyz_m']],
                    'obb_2d': [round(float(v), 5) for v in o['obb_2d']],
                    'z_bounds_map': [round(float(v), 5) for v in o['z_bounds_map']],
                    'matrix_4x4': o['matrix_4x4'],
                    'color_hex': o['color_hex'],
                }
                for o in cfg.get('_env_derived', [])
            ]

            dog_min_gap = float(cfg['collision'].get('dog_safe_radius_m', 0.58))
            layout_warnings = detect_scene_layout_warnings(wp_items, env_items, dog_min_gap_m=dog_min_gap)

            return {
                'asset_mode': cfg.get('_asset_mode', 'local_real'),
                'scene_id': cfg['scene']['scene_id'],
                'scene_name': cfg['scene'].get('scene_name', ''),
                'active_workpieces': list(cfg['scene']['workpiece_order']),
                'hardware_mesh_dirs': dict(cfg.get('_hardware_mesh_dirs', {})),
                'hardware_custom_cad': copy.deepcopy(cfg.get('hardware_custom_cad', {})),
                'hardware_mounts': {
                    'dog_model': cfg['robot']['dog_model'],
                    'arm_model': cfg['arm_model']['model_name'],
                    'arm_urdf_path': cfg['arm_model']['urdf_path'],
                    'arm_real_total_mass_kg': float(cfg['arm_model']['real_total_mass_kg']),
                    'dog_to_arm_xyz_m': [round(float(v), 5) for v in cfg['robot']['dog_to_arm_xyz_m']],
                    'dog_to_arm_rpy_deg': [round(math.degrees(float(v)), 3) for v in cfg['robot']['dog_to_arm_rpy_rad']],
                    'sensor_standoff_m': round(float(cfg['precision_scan']['scan_standoff_m']), 5),
                },
                'workpieces': wp_items,
                'environment_obstacles': env_items,
                'layout_warnings': layout_warnings,
            }

    def upload_cad_asset(
        self,
        category: str,
        filename: str,
        raw_bytes: bytes,
        item_id: str = '',
        label: str = '',
        unit_scale: float = 1.0,
    ) -> CadUploadResult:
        """上传并导入硬件 / 工件 / 环境 CAD 文件，自动注册或替换至当前工作区。"""
        imported = import_cad_bytes(
            app_root=self.app_root,
            category=category,
            item_id=item_id or filename,
            filename=filename,
            raw_bytes=raw_bytes,
            unit_scale=unit_scale,
        )

        with self._lock:
            cfg = self.base_cfg
            iid = imported['item_id']
            disp_label = label.strip() or iid
            seams_rel = ''
            seam_count = 0
            msg = ''

            if category == 'workpiece':
                bmin = imported['bbox_min_m']
                bmax = imported['bbox_max_m']
                lx = max(0.20, bmax[0] - bmin[0])
                ly = max(0.20, bmax[1] - bmin[1])
                wps = cfg['scene']['workpieces']

                if iid in wps:
                    # 替换已有工件网格，保留原摆放位置与焊缝（若无焊缝则补自动示例缝）
                    wps[iid]['body_mesh'] = imported['mesh_path']
                    wps[iid]['welds_mesh'] = ''
                    wps[iid]['bbox_min_m'] = bmin
                    wps[iid]['bbox_max_m'] = bmax
                    wps[iid]['scale'] = 1.0
                    if label.strip():
                        wps[iid]['label'] = disp_label
                    msg = f'已替换工件 {iid} 的 CAD 网格（{imported["num_faces"]} 面片）'
                else:
                    # 新增工件：自动错开已有工件摆放位置，避免初始重叠
                    new_x = 0.0
                    if cfg.get('_wp_derived'):
                        max_x = max(we['wp_box'][1] for we in cfg['_wp_derived'].values())
                        new_x = round(max_x + 0.5 * lx + 1.5, 3)
                    # 生成默认 4 条外沿示例焊缝，立即可规划，后续可上传真实 seams.json 替换
                    auto_seams = generate_auto_seams_for_workpiece(iid, bmin, bmax, n_pts=10)
                    seams_dir = os.path.join(self.app_root, 'assets', 'uploads', 'seams')
                    os.makedirs(seams_dir, exist_ok=True)
                    seams_abs = os.path.join(seams_dir, f'{iid}_auto_seams.json')
                    with open(seams_abs, 'w', encoding='utf-8', newline='\n') as f:
                        json.dump({'workpieces': [{'id': iid, 'seams': auto_seams}]}, f, ensure_ascii=False, indent=2)
                    seams_rel = os.path.relpath(seams_abs, self.app_root).replace('\\', '/')
                    seam_count = len(auto_seams)

                    wps[iid] = {
                        'label': disp_label,
                        'frame_id': iid,
                        'body_mesh': imported['mesh_path'],
                        'welds_mesh': '',
                        'seams_file': seams_rel,
                        'scale': 1.0,
                        'T_map_workpiece': {'xyz_m': [new_x, 0.0, 0.45], 'rpy_deg': [0.0, 0.0, 0.0]},
                        'bbox_min_m': bmin,
                        'bbox_max_m': bmax,
                        'enable_workstand': False,
                        'stand_footprint_xy_m': [0.0, 0.0],
                        'clamps_in_workpiece_frame': [],
                    }
                    if iid not in cfg['scene']['workpiece_order']:
                        cfg['scene']['workpiece_order'].append(iid)
                    msg = f'已导入新工件 {iid}（自动生成 {seam_count} 条示例焊缝，可继续上传真实 seams.json 替换）'
                cfg['_asset_mode'] = 'custom_uploaded'

            elif category == 'environment':
                obs_list = cfg['scene'].setdefault('environment_obstacles_map', [])
                existing = next((o for o in obs_list if o.get('obstacle_id') == iid), None)
                if existing is not None:
                    existing['kind'] = 'mesh'
                    existing['mesh_path'] = imported['mesh_path']
                    existing['bbox_min_local_m'] = imported['bbox_min_m']
                    existing['bbox_max_local_m'] = imported['bbox_max_m']
                    existing['scale'] = 1.0
                    if label.strip():
                        existing['name'] = disp_label
                    msg = f'已替换环境障碍 CAD: {iid}'
                else:
                    obs_list.append({
                        'obstacle_id': iid,
                        'name': disp_label,
                        'kind': 'mesh',
                        'mesh_path': imported['mesh_path'],
                        'xyz_m': [1.8, -1.5, 0.0],
                        'rpy_deg': [0.0, 0.0, 0.0],
                        'scale': 1.0,
                        'bbox_min_local_m': imported['bbox_min_m'],
                        'bbox_max_local_m': imported['bbox_max_m'],
                        'color_hex': '#64748b',
                        'enabled': True,
                    })
                    msg = f'已添加环境障碍 CAD: {iid}（已接入 2D A* 与 3D FCL/FOV 避障）'
                cfg['_asset_mode'] = 'custom_uploaded'

            else:
                slot = category.replace('hardware_', '')  # dog | arm | torch | sensor
                hslots = cfg.setdefault('hardware_custom_cad', {})
                entry = hslots.setdefault(slot, {'mesh_path': '', 'xyz_m': [0.0, 0.0, 0.0], 'rpy_deg': [0.0, 0.0, 0.0], 'scale': 1.0})
                if imported['kind'] == 'urdf':
                    entry['urdf_path'] = imported['urdf_path']
                    cfg['arm_model']['urdf_path'] = imported['urdf_path']
                    msg = f'已上传替换机械臂 URDF（{imported["urdf_summary"]["num_movable_joints"]} 自由度）'
                else:
                    entry['mesh_path'] = imported['mesh_path']
                    entry['scale'] = 1.0
                    msg = f'已上传替换硬件 [{slot}] CAD 网格（{imported["num_faces"]} 面片）'
                cfg['_asset_mode'] = 'custom_uploaded'

            rebuild_arm_mass_audit(cfg)
            rebuild_scene_derived(cfg, self.app_root)
            ws = self.get_workspace_state()

        return CadUploadResult(
            category=category,
            item_id=iid,
            label=disp_label,
            mesh_path=imported.get('mesh_path', ''),
            seams_file=seams_rel,
            urdf_path=imported.get('urdf_path', ''),
            bbox_min_m=imported.get('bbox_min_m', []),
            bbox_max_m=imported.get('bbox_max_m', []),
            num_faces=int(imported.get('num_faces', 0)),
            seam_count=seam_count,
            message=msg,
            workspace=ws,
        )

    def upload_workpiece_seams(self, wid: str, raw_bytes: bytes) -> CadUploadResult:
        """上传或替换指定工件的焊缝标注 JSON。"""
        with self._lock:
            if wid not in self.base_cfg['scene']['workpieces']:
                raise KeyError(f'工件不存在: {wid}')
            seams_rel, scnt = import_seams_json_bytes(self.app_root, wid, raw_bytes)
            self.base_cfg['scene']['workpieces'][wid]['seams_file'] = seams_rel
            self.base_cfg['_asset_mode'] = 'custom_uploaded'
            rebuild_scene_derived(self.base_cfg, self.app_root)
            ws = self.get_workspace_state()
        return CadUploadResult(
            category='seams',
            item_id=wid,
            label=wid,
            seams_file=seams_rel,
            seam_count=scnt,
            message=f'已为工件 {wid} 导入 {scnt} 条焊缝标注',
            workspace=ws,
        )

    def update_workpiece_transform(self, wid: str, upd: WorkpieceTransformUpdate) -> Dict[str, Any]:
        """更新指定工件的 6-DoF 摆放位姿、缩放、工装台尺寸与参与状态。"""
        with self._lock:
            wps = self.base_cfg['scene']['workpieces']
            if wid not in wps:
                raise KeyError(f'工件不存在: {wid}')
            wp = wps[wid]
            if upd.xyz_m is not None:
                wp['T_map_workpiece']['xyz_m'] = [float(v) for v in upd.xyz_m]
            if upd.rpy_deg is not None:
                wp['T_map_workpiece']['rpy_deg'] = [float(v) for v in upd.rpy_deg]
            if upd.scale is not None:
                wp['scale'] = float(upd.scale)
            if upd.label is not None and upd.label.strip():
                wp['label'] = upd.label.strip()
            if upd.stand_footprint_xy_m is not None:
                wp['stand_footprint_xy_m'] = [max(0.10, float(v)) for v in upd.stand_footprint_xy_m]
            if upd.enabled is not None:
                order = self.base_cfg['scene']['workpiece_order']
                if upd.enabled and wid not in order:
                    order.append(wid)
                elif (not upd.enabled) and wid in order and len(order) > 1:
                    order.remove(wid)
            rebuild_scene_derived(self.base_cfg, self.app_root)
            return self.get_workspace_state()

    def reorder_workpieces(self, new_order: List[str]) -> Dict[str, Any]:
        """调整多工件作业先后顺序（同时重排已启用工件执行序与工作区列表展示序）。"""
        with self._lock:
            wps = self.base_cfg['scene']['workpieces']
            unknown = [w for w in new_order if w not in wps]
            if unknown:
                raise KeyError(f'包含未知工件 ID: {unknown}')
            dedup: List[str] = []
            for w in new_order:
                if w not in dedup:
                    dedup.append(w)
            # 1. 重排 workpieces 字典顺序以保持前端表格视觉顺序一致
            full_order = list(dedup) + [w for w in wps.keys() if w not in dedup]
            self.base_cfg['scene']['workpieces'] = {w: wps[w] for w in full_order}
            # 2. 更新激活工件执行顺序 workpiece_order（保留原有启用集合，按新顺序排列）
            enabled_set = set(self.base_cfg['scene'].get('workpiece_order', []))
            new_active = [w for w in full_order if w in enabled_set]
            if not new_active:
                new_active = [full_order[0]]
            self.base_cfg['scene']['workpiece_order'] = new_active
            rebuild_scene_derived(self.base_cfg, self.app_root)
            return self.get_workspace_state()

    def delete_workpiece(self, wid: str) -> Dict[str, Any]:
        """从工作区移除指定工件（至少保留 1 个工件）。"""
        with self._lock:
            wps = self.base_cfg['scene']['workpieces']
            if wid not in wps:
                raise KeyError(f'工件不存在: {wid}')
            if len(wps) <= 1:
                raise ValueError('工作区至少需要保留 1 个工件，可先上传新工件再删除旧工件')
            del wps[wid]
            order = [w for w in self.base_cfg['scene']['workpiece_order'] if w != wid]
            if not order:
                order = [next(iter(wps.keys()))]
            self.base_cfg['scene']['workpiece_order'] = order
            rebuild_scene_derived(self.base_cfg, self.app_root)
            return self.get_workspace_state()

    def add_environment_box(self, req: EnvironmentObstacleCreateBox) -> Dict[str, Any]:
        """新增参数化环境障碍盒（立柱/护栏/工装桌等）。"""
        with self._lock:
            obs_list = self.base_cfg['scene'].setdefault('environment_obstacles_map', [])
            oid = sanitize_id(req.obstacle_id or f'box_{len(obs_list) + 1:02d}', fallback='env_box')
            if any(o.get('obstacle_id') == oid for o in obs_list):
                oid = f'{oid}_{uuid.uuid4().hex[:4]}'
            obs_list.append({
                'obstacle_id': oid,
                'name': req.name,
                'kind': 'box',
                'center_xyz_m': [float(v) for v in req.center_xyz_m],
                'size_xyz_m': [max(0.02, float(v)) for v in req.size_xyz_m],
                'rpy_deg': [float(v) for v in req.rpy_deg],
                'color_hex': req.color_hex,
                'enabled': bool(req.enabled),
            })
            rebuild_scene_derived(self.base_cfg, self.app_root)
            return self.get_workspace_state()

    def update_environment_transform(self, oid: str, upd: EnvironmentObstacleTransformUpdate) -> Dict[str, Any]:
        """更新指定环境障碍 CAD 或障碍盒的 6-DoF 位姿、缩放与启用状态。"""
        with self._lock:
            obs_list = self.base_cfg['scene'].get('environment_obstacles_map', []) or []
            target = next((o for o in obs_list if o.get('obstacle_id') == oid), None)
            if target is None:
                raise KeyError(f'环境障碍不存在: {oid}')
            if upd.name is not None and upd.name.strip():
                target['name'] = upd.name.strip()
            if upd.xyz_m is not None:
                vals = [float(v) for v in upd.xyz_m]
                if target.get('kind') == 'mesh':
                    target['xyz_m'] = vals
                else:
                    target['center_xyz_m'] = vals
            if upd.rpy_deg is not None:
                target['rpy_deg'] = [float(v) for v in upd.rpy_deg]
            if upd.size_xyz_m is not None and target.get('kind') != 'mesh':
                target['size_xyz_m'] = [max(0.02, float(v)) for v in upd.size_xyz_m]
            if upd.scale is not None and target.get('kind') == 'mesh':
                target['scale'] = float(upd.scale)
            if upd.color_hex is not None:
                target['color_hex'] = upd.color_hex
            if upd.enabled is not None:
                target['enabled'] = bool(upd.enabled)
            rebuild_scene_derived(self.base_cfg, self.app_root)
            return self.get_workspace_state()

    def delete_environment_obstacle(self, oid: str) -> Dict[str, Any]:
        """移除指定环境障碍物。"""
        with self._lock:
            obs_list = self.base_cfg['scene'].get('environment_obstacles_map', []) or []
            new_list = [o for o in obs_list if o.get('obstacle_id') != oid]
            if len(new_list) == len(obs_list):
                raise KeyError(f'环境障碍不存在: {oid}')
            self.base_cfg['scene']['environment_obstacles_map'] = new_list
            rebuild_scene_derived(self.base_cfg, self.app_root)
            return self.get_workspace_state()

    def update_hardware_transform(self, upd: HardwareTransformUpdate) -> Dict[str, Any]:
        """更新硬件安装外参（机械臂装狗偏移/姿态、自重、自定义焊枪/相机/机身 CAD 偏置）。"""
        with self._lock:
            cfg = self.base_cfg
            if upd.dog_to_arm_xyz_m is not None:
                cfg['robot']['dog_to_arm_xyz_m'] = [float(v) for v in upd.dog_to_arm_xyz_m]
            if upd.dog_to_arm_rpy_deg is not None:
                cfg['robot']['dog_to_arm_rpy_rad'] = [math.radians(float(v)) for v in upd.dog_to_arm_rpy_deg]
            if upd.arm_real_total_mass_kg is not None:
                cfg['arm_model']['real_total_mass_kg'] = float(upd.arm_real_total_mass_kg)
                rebuild_arm_mass_audit(cfg)
            if upd.sensor_standoff_m is not None:
                cfg['precision_scan']['scan_standoff_m'] = float(upd.sensor_standoff_m)

            hslots = cfg.setdefault('hardware_custom_cad', {})
            if upd.dog_cad_xyz_m is not None:
                hslots.setdefault('dog', {})['xyz_m'] = [float(v) for v in upd.dog_cad_xyz_m]
            if upd.dog_cad_rpy_deg is not None:
                hslots.setdefault('dog', {})['rpy_deg'] = [float(v) for v in upd.dog_cad_rpy_deg]
            if upd.torch_cad_xyz_m is not None:
                hslots.setdefault('torch', {})['xyz_m'] = [float(v) for v in upd.torch_cad_xyz_m]
            if upd.torch_cad_rpy_deg is not None:
                hslots.setdefault('torch', {})['rpy_deg'] = [float(v) for v in upd.torch_cad_rpy_deg]
            if upd.sensor_cad_xyz_m is not None:
                hslots.setdefault('sensor', {})['xyz_m'] = [float(v) for v in upd.sensor_cad_xyz_m]
            if upd.sensor_cad_rpy_deg is not None:
                hslots.setdefault('sensor', {})['rpy_deg'] = [float(v) for v in upd.sensor_cad_rpy_deg]
            return self.get_workspace_state()

    def reset_workspace(self) -> Dict[str, Any]:
        """重置工作区硬件、工件与环境配置回默认 YAML 基线。"""
        with self._lock:
            self.base_cfg = load_app_config(app_root=self.app_root)
            return self.get_workspace_state()

    # ==========================================================================
    # 离线规划异步重算、焊缝顺序重排与方案对比
    # ==========================================================================

    def submit_replan(self, req: ReplanRequest) -> JobStatusResponse:
        """提交异步重算任务，立即返回 job_id 与初始状态。"""
        job_id = f'job_{uuid.uuid4().hex[:10]}'
        base_pid = req.base_plan_id or self.current_plan_id
        job = JobStatusResponse(
            job_id=job_id,
            state=JobState.QUEUED,
            progress_pct=0.0,
            stage='queued',
            message='已加入后台规划队列...',
            elapsed_sec=0.0,
            base_plan_id=base_pid,
            request_summary=req.model_dump(mode='json', exclude_none=True),
        )
        with self._lock:
            self.jobs[job_id] = job
            cfg_snapshot = copy.deepcopy(self.base_cfg)

        th = threading.Thread(
            target=self._run_job_thread,
            args=(job_id, req, cfg_snapshot),
            daemon=True,
            name=f'replan-{job_id}',
        )
        th.start()
        return job.model_copy(deep=True)

    def _run_job_thread(self, job_id: str, req: ReplanRequest, cfg_snapshot: Dict[str, Any]) -> None:
        t0 = time.time()

        def _update(pct: float, stage: str, msg: str, state: JobState = JobState.RUNNING, plan_id: Optional[str] = None, err: Optional[str] = None) -> None:
            with self._lock:
                j = self.jobs[job_id]
                j.state = state
                j.progress_pct = round(max(0.0, min(100.0, float(pct))), 1)
                j.stage = stage
                j.message = msg
                j.elapsed_sec = round(time.time() - t0, 2)
                if plan_id is not None:
                    j.plan_id = plan_id
                if err is not None:
                    j.error = err

        _update(1.0, 'starting', '正在初始化离线规划内核...')
        try:
            plan = run_mission_pipeline(
                base_cfg=cfg_snapshot,
                req=req,
                progress_cb=lambda pct, stg, msg: _update(pct, stg, msg),
            )
            self._register_plan(plan, make_current=True)
            _update(
                100.0,
                'succeeded',
                f'规划完成：{plan.metadata.mission_totals["weld_stations"]} 站 / '
                f'{plan.metadata.mission_totals.get("capture_viewpoints", 0)} 采集点 / '
                f'{plan.metadata.mission_totals.get("weld_tasks", 0)} 焊接任务（外露长度覆盖 '
                f'{plan.metadata.overall_coverage.exposed_accessible.len_pct}%）',
                state=JobState.SUCCEEDED,
                plan_id=plan.metadata.plan_id,
            )
        except Exception as exc:
            _update(100.0, 'failed', f'规划失败: {exc}', state=JobState.FAILED, err=str(exc))

    def apply_seam_order(self, plan_id: str, req: SeamOrderUpdateRequest) -> Dict[str, Any]:
        """更新焊缝工艺顺序：支持复用当前站位秒级重排，或触发完整异步重算。"""
        plan = self.get_plan(plan_id)
        if plan is None:
            raise KeyError(f'未找到方案: {plan_id}')

        if not req.recompute_stations:
            new_plan = reorder_existing_plan(plan, self.base_cfg, req)
            self._register_plan(new_plan, make_current=True)
            return {'mode': 'instant_reorder', 'plan': new_plan}

        replan_req = ReplanRequest(
            scene_id=plan.metadata.scene_id,
            active_workpieces=list(plan.metadata.active_workpieces),
            fov_hard_constraint=bool(plan.metadata.planning_params.get('fov_hard_constraint', True)),
            enabled_stances=list(plan.metadata.planning_params.get('enabled_stances', [])),
            capture_num_viewpoints=int(plan.metadata.planning_params.get('capture_num_viewpoints', 4)),
            weld_step_m=float(plan.metadata.planning_params.get('weld_step_m', 0.010)),
            seam_order=list(req.seam_order),
            seam_priorities=dict(req.seam_priorities),
            enforce_strict_seam_order=bool(req.enforce_strict_seam_order),
            base_plan_id=plan.metadata.plan_id,
            note='按新焊缝工艺顺序重算站位',
        )
        job = self.submit_replan(replan_req)
        return {'mode': 'async_replan', 'job': job}

    def compare_plans(self, base_id: str, target_id: str) -> PlanComparisonResponse:
        """比较两个缓存方案的前后覆盖率、站位数与 7 类不可达原因差值。"""
        base = self.get_plan(base_id)
        target = self.get_plan(target_id)
        if base is None:
            raise KeyError(f'基准方案不存在: {base_id}')
        if target is None:
            raise KeyError(f'目标方案不存在: {target_id}')
        return compare_mission_plans(base, target)

    def get_public_default_config(self) -> Dict[str, Any]:
        """返回去除内部派生 numpy 字段的纯 JSON 兼容当前配置字典。"""
        with self._lock:
            c = copy.deepcopy(self.base_cfg)
            return {
                'config_files': c['config_files'],
                'asset_mode': c.get('_asset_mode', 'local_real'),
                'profile_id': c['profile_id'],
                'robot': c['robot'],
                'arm_model': {k: v for k, v in c['arm_model'].items() if k != 'link_masses_urdf_raw'},
                'arm_mass_audit': c['_arm_mass_audit'],
                'hardware_mesh_dirs': c.get('_hardware_mesh_dirs', {}),
                'hardware_custom_cad': c.get('hardware_custom_cad', {}),
                'torch': c['torch'],
                'laser_sensor': c['laser_sensor'],
                'stability': c['stability'],
                'collision': c['collision'],
                'scene': c['scene'],
                'registration_capture': c.get('registration_capture', {}),
                'precision_scan': c['precision_scan'],
                'welding_process': c['welding_process'],
                'planner': c['planner'],
            }
