"""
================================================================================
文件：client_qt/scene_renderer.py
用途：基于 PyVista + pyvistaqt.QtInteractor 的本地 GPU 流畅 3D 渲染组件。
核心特性：
  1. 一次加载并缓存 Q2B 13 连杆 STL、JAKA Zu7 7 连杆 STL、参数化 35° 弯颈焊枪与
     IL-PF170 盒体，逐帧仅更新各 Actor 的 4x4 user_matrix，确保 60 FPS 零卡顿；
  2. 实时渲染双工件/单工件 STL、内缩工装台、随动压块、带序号焊接站位与 2D 避障路线；
  3. 实时渲染 IL-PF170 动态红色激光扇面与已扫焊缝高亮曲线（单缝扫描预览核心画面）；
  4. 实时渲染整机 3D 质心球、重力垂线、地面投影盘、支撑多边形与最近边安全裕度线，
     按 STABLE(绿) / WARN(黄) / UNSTABLE(红) 同步变色；
  5. 支持 3D 视窗点击拾取焊缝并联动左侧树，以及全景/俯视/聚焦焊缝视角快捷切换。
================================================================================
"""
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QVBoxLayout, QWidget

from core.q2b_posture import LEG_PREFIXES, compute_q2b_link_transforms, support_polygon_world
from core.torch_sensor import BentTorchSensorModel
from core.transforms import make_T, rot_y, xyzrpy_to_T
from shared.mission_models import MissionPlan
from .animation_engine import FrameState, MissionAnimationBuilder


def _pose_scale_matrix(xyz_m: Sequence[float], rpy_deg: Sequence[float], scale: float = 1.0) -> np.ndarray:
    """构造 6-DoF 刚体变换与统一缩放复合 4x4 矩阵 T_map_local @ diag(s, s, s, 1)。"""
    T = xyzrpy_to_T(xyz_m, [math.radians(float(v)) for v in rpy_deg])
    if abs(float(scale) - 1.0) > 1e-9:
        S = np.diag([float(scale), float(scale), float(scale), 1.0])
        return T @ S
    return T


def _pose_box_matrix(xyz_m: Sequence[float], rpy_deg: Sequence[float], size_xyz_m: Sequence[float]) -> np.ndarray:
    """构造单位立方体 [-0.5, 0.5]^3 的 6-DoF 位姿与长宽高 [Lx, Ly, Lz] 复合变换矩阵。"""
    T = xyzrpy_to_T(xyz_m, [math.radians(float(v)) for v in rpy_deg])
    S = np.diag([max(0.01, float(size_xyz_m[0])), max(0.01, float(size_xyz_m[1])), max(0.01, float(size_xyz_m[2])), 1.0])
    return T @ S


def _prepare_crisp_cad_mesh(mesh_path: str, feature_angle: float = 28.0) -> Tuple[pv.PolyData, Optional[pv.PolyData]]:
    """按 CAD「带边线上色」标准预处理网格：锐边法向拆分消除 90° 拐角发糊暗斑，并提取清晰特征轮廓线。"""
    raw = pv.read(mesh_path)
    try:
        shaded = raw.compute_normals(
            cell_normals=True,
            point_normals=True,
            split_vertices=True,
            feature_angle=float(feature_angle),
            auto_orient_normals=False,
            inplace=False,
        )
    except Exception:
        shaded = raw
    edges = None
    try:
        fe = raw.extract_feature_edges(
            boundary_edges=True,
            feature_edges=True,
            manifold_edges=False,
            non_manifold_edges=False,
            feature_angle=float(feature_angle),
        )
        if fe is not None and fe.n_cells > 0:
            edges = fe
    except Exception:
        edges = None
    return shaded, edges


def _np4_to_vtk_mat(T: np.ndarray):
    """将 4x4 numpy 矩阵转换为 PyVista / VTK 可直接赋值的 4x4 矩阵。"""
    return np.asarray(T, dtype=np.float64)


def _cylinder_between(p0: Sequence[float], p1: Sequence[float], radius: float, resolution: int = 16) -> pv.PolyData:
    """构造两点间的圆柱体网格（用于参数化弯颈焊枪与连线几何）。"""
    a = np.asarray(p0, dtype=np.float64)
    b = np.asarray(p1, dtype=np.float64)
    d = b - a
    L = float(np.linalg.norm(d))
    if L < 1e-6:
        return pv.Sphere(radius=radius, center=a)
    return pv.Cylinder(center=0.5 * (a + b), direction=d / L, radius=radius, height=L, resolution=resolution)


def _polyline_mesh(pts: Sequence[Sequence[float]]) -> pv.PolyData:
    """将有序 3D 点列构造为 PyVista 多段线 PolyData。"""
    arr = np.asarray(pts, dtype=np.float64)
    if len(arr) < 2:
        return pv.PolyData(np.zeros((2, 3), dtype=np.float64))
    cells = np.hstack([[len(arr)], np.arange(len(arr), dtype=np.int64)])
    mesh = pv.PolyData(arr)
    mesh.lines = cells
    return mesh


def _clean_polyline_pts(pts: Sequence[Sequence[float]], min_step: float = 1e-5) -> np.ndarray:
    """过滤折线中连续重合点，防止 VTK vtkTubeFilter 遇到零长线段产生法向退化。"""
    arr = np.asarray(pts, dtype=np.float64)
    if len(arr) < 2:
        return arr
    kept = [arr[0]]
    for p in arr[1:]:
        if float(np.linalg.norm(p - kept[-1])) >= min_step:
            kept.append(p)
    if len(kept) < 2:
        return arr[:2]
    return np.asarray(kept, dtype=np.float64)


def _build_seam_tubes_mesh(polylines: Sequence[np.ndarray], radius: float = 0.0048, n_sides: int = 10) -> Optional[pv.PolyData]:
    """将若干条 3D 焊缝折线构建为真实世界尺度 3D 实心圆柱管体网格（放大到 2 cm 特写依然粗壮清晰不消失）。"""
    tubes: List[pv.PolyData] = []
    for raw_pts in polylines:
        pts = _clean_polyline_pts(raw_pts)
        if len(pts) < 2:
            continue
        line = _polyline_mesh(pts)
        try:
            t = line.tube(radius=float(radius), n_sides=int(n_sides), capping=True)
            if t is not None and t.n_points > 0:
                tubes.append(t)
        except Exception:
            for k in range(len(pts) - 1):
                tubes.append(_cylinder_between(pts[k], pts[k + 1], radius=float(radius), resolution=int(n_sides)))
    if not tubes:
        return None
    return tubes[0] if len(tubes) == 1 else pv.merge(tubes)


def _apply_overlay_polygon_offset(actor: Any, factor: float = -6.0, units: float = -6.0) -> None:
    """对贴附在工件表面的 3D 焊缝管体开启 VTK 深度偏移，彻底消除近景放大时的 Z-fighting 闪烁与遮挡消失。"""
    if actor is None:
        return
    try:
        mapper = actor.GetMapper()
        if mapper is not None:
            mapper.SetResolveCoincidentTopologyToPolygonOffset()
            mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(float(factor), float(units))
    except Exception:
        pass


def _short_seam_tag(seam_id: str, weld_order: int = 0) -> str:
    """构造紧凑可读的 3D 焊缝编号标签（例如 #1 S01），与左侧表格工艺序一一对应。"""
    parts = seam_id.split('_')
    suffix = parts[-1]
    if len(parts) >= 2 and parts[-2].lower() == 'seam':
        short = f'S{suffix}'
    else:
        short = suffix[:6]
    return f'#{weld_order} {short}' if weld_order > 0 else short


def _hex_to_rgb01(color_hex: str) -> Tuple[float, float, float]:
    s = str(color_hex or '#64748b').lstrip('#')
    if len(s) != 6:
        return (0.39, 0.45, 0.55)
    return (int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0)


class WeldSceneWidget(QWidget):
    """嵌入 PySide6 主窗口中央的 PyVista / VTK 3D 交互渲染视窗。"""

    seam_picked = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.plotter = QtInteractor(self)
        lay.addWidget(self.plotter.interactor)

        self.plotter.set_background('#0d1424', top='#18253e')
        self.plotter.add_axes(color='#cbd5e1')

        self.assets_root: str = ''
        self.plan: Optional[MissionPlan] = None
        self.anim_builder: Optional[MissionAnimationBuilder] = None

        # 刚体 Actor 字典（逐帧仅更新 user_matrix）
        self.q2b_actors: Dict[str, Any] = {}
        self.arm_actors: Dict[str, Any] = {}
        self.torch_actor: Any = None
        self.sensor_actor: Any = None
        self._custom_hw_mats: Dict[str, np.ndarray] = {}

        # 可实时 6-DoF 调位预览的工件（含本体、轮廓线、焊缝与可选压块刚体组）与环境障碍 Actor 字典
        self.workpiece_actors: Dict[str, Any] = {}
        self.workpiece_group_actors: Dict[str, List[Any]] = {}
        self._wp_cur_matrix: Dict[str, np.ndarray] = {}
        self.env_actors: Dict[str, Any] = {}
        self.env_group_actors: Dict[str, List[Any]] = {}
        self._env_kind_by_id: Dict[str, str] = {}
        self._env_size_by_id: Dict[str, List[float]] = {}
        self._env_orig_color: Dict[str, str] = {}
        self._colliding_ids: set = set()

        # 动态图元缓存（就地更新 points 与颜色，不反复创建销毁）
        self.laser_fan_mesh: Optional[pv.PolyData] = None
        self.laser_fan_actor: Any = None
        self.capture_frustum_mesh: Optional[pv.PolyData] = None
        self.capture_frustum_actor: Any = None
        self.capture_target_actor: Any = None
        self.weld_arc_actor: Any = None
        self.scanned_line_actor: Any = None
        self.welded_line_actor: Any = None
        self.selected_seam_actor: Any = None
        self.selected_seam_extra_actors: List[Any] = []
        self.seam_labels_actor: Any = None
        self._seam_labels_visible: bool = True

        # 重心稳定性 3D 图元
        self.com_sphere_actor: Any = None
        self.com_proj_actor: Any = None
        self.com_plumb_mesh: Optional[pv.PolyData] = None
        self.com_plumb_actor: Any = None
        self.com_poly_mesh: Optional[pv.PolyData] = None
        self.com_poly_actor: Any = None
        self.com_margin_mesh: Optional[pv.PolyData] = None
        self.com_margin_actor: Any = None

        # 静态场景与焊缝拾取索引（同时保存 workpiece_frame 局部点列与工艺序号以便 3D 标签与调位联动）
        self._seam_centers: Dict[str, np.ndarray] = {}
        self._seam_pts_map: Dict[str, np.ndarray] = {}
        self._seam_pts_wp: Dict[str, np.ndarray] = {}
        self._seam_wid: Dict[str, str] = {}
        self._seam_order_map: Dict[str, int] = {}
        self._selected_seam_id: Optional[str] = None
        self._robot_loaded = False

        # 注册右键/Shift+左键点击 3D 拾取最近焊缝
        try:
            self.plotter.enable_point_picking(
                callback=self._on_3d_pick,
                show_message=False,
                show_point=False,
                left_clicking=False,
            )
        except Exception:
            pass

    def _on_3d_pick(self, picked_pt) -> None:
        """在 3D 视窗右键拾取空间点，匹配 0.18 m 范围内最近的焊缝并联动左侧树。"""
        if picked_pt is None or not self._seam_pts_map:
            return
        pt = np.asarray(picked_pt, dtype=np.float64)
        best_sid = None
        best_d = 0.22
        for sid, arr in self._seam_pts_map.items():
            d = float(np.min(np.linalg.norm(arr - pt[None, :], axis=1)))
            if d < best_d:
                best_d = d
                best_sid = sid
        if best_sid:
            self.highlight_seam(best_sid)
            self.seam_picked.emit(best_sid)

    def _build_torch_and_sensor_meshes(self, torch_g: BentTorchSensorModel) -> Tuple[pv.PolyData, pv.PolyData]:
        """在 Link_6 局部坐标系下构建 35° 外置弯颈焊枪（合并网格）与 IL-PF170 传感器盒体网格。"""
        parts = []
        # 9-法兰盘
        parts.append(_cylinder_between([0, 0, 0], [0, 0, torch_g.flange_thick], torch_g.flange_r))
        # 8-外置 L 形支架与抱箍
        parts.append(pv.Box(bounds=(-0.007, torch_g.off_x + 0.01, -0.013, 0.013, 0.014, 0.032)))
        parts.append(pv.Box(bounds=(torch_g.off_x - 0.025, torch_g.off_x + 0.025, -0.026, 0.026, torch_g.brk_z - 0.016, torch_g.brk_z + 0.016)))
        # 7-防碰撞传感器与后置电缆
        parts.append(_cylinder_between(
            [torch_g.off_x, 0.0, torch_g.clutch_front_z - torch_g.clutch_len],
            [torch_g.off_x, 0.0, torch_g.clutch_front_z],
            torch_g.clutch_r,
        ))
        parts.append(_cylinder_between(torch_g.cable_p0, torch_g.cable_p1, torch_g.cable_r))
        # 1-鹅颈弯弧两段
        p_c0 = torch_g.T_6_clutch[:3, 3]
        p_cm = p_c0 + torch_g.arc_mid_in_clutch
        p_ce = p_c0 + torch_g.arc_end_in_clutch
        parts.append(_cylinder_between(p_c0, p_cm, torch_g.neck_r))
        parts.append(_cylinder_between(p_cm, p_ce, torch_g.neck_r))
        # 2~6-绝缘套 + 紫铜喷嘴 + 焊丝
        Rn, pn = torch_g.T_6_noz[:3, :3], torch_g.T_6_noz[:3, 3]
        p_tip = pn + Rn @ np.array([0.0, 0.0, torch_g.noz_total - torch_g.stick_l])
        p_wire = pn + Rn @ np.array([0.0, 0.0, torch_g.noz_total])
        parts.append(_cylinder_between(pn, p_tip, torch_g.noz_r))
        parts.append(_cylinder_between(p_tip, p_wire, 0.0025))
        torch_merged = pv.merge(parts)

        # IL-PF170 传感器盒体 + 支架（位于 Link_6 局部系）
        bs = torch_g.sensor_box
        sbox = pv.Box(bounds=(-0.5 * bs[0], 0.5 * bs[0], -0.5 * bs[1], 0.5 * bs[1], -0.5 * bs[2], 0.5 * bs[2]))
        sbox.transform(torch_g.T_6_sensor_box, inplace=True)
        sbrk = _cylinder_between(p_cm, torch_g.T_6_sensor_box[:3, 3], torch_g.bracket_r * 0.85)
        sensor_merged = pv.merge([sbox, sbrk])
        return torch_merged, sensor_merged

    def _setup_cad_lighting(self) -> None:
        """配置三点 CAD 工作室光照与抗锯齿，令钣金/铝托盘筋板、槽口与折边层次分明。"""
        try:
            self.plotter.remove_all_lights()
            # 主光（暖白，来自前上方，突出顶面与侧壁明暗层次）
            key = pv.Light(position=(4.0, -5.0, 7.0), focal_point=(1.8, 0.0, 0.4), color='#ffffff', intensity=0.85)
            # 补光（冷白，来自后侧上方，照亮背阴凹槽避免一团黑）
            fill = pv.Light(position=(-3.0, 5.5, 5.0), focal_point=(1.8, 0.0, 0.4), color='#dbeafe', intensity=0.55)
            # 轮廓顶光（从正上方斜照，增强内部焊缝沟槽深度对比）
            rim = pv.Light(position=(2.0, 1.5, 9.0), focal_point=(1.8, 0.0, 0.4), color='#f8fafc', intensity=0.40)
            self.plotter.add_light(key)
            self.plotter.add_light(fill)
            self.plotter.add_light(rim)
        except Exception:
            pass
        try:
            self.plotter.enable_anti_aliasing('fxaa')
        except Exception:
            pass

    def load_scene(self, assets_root: str, plan: MissionPlan, anim_builder: MissionAnimationBuilder) -> None:
        """重建整个 3D 场景（地面、高清锐边工件+同步焊缝组、障碍、站位、路线、机器人与质心图元）。"""
        self.assets_root = assets_root
        self.plan = plan
        self.anim_builder = anim_builder
        self._selected_seam_id = None
        self._seam_centers.clear()
        self._seam_pts_map.clear()
        self._seam_pts_wp.clear()
        self._seam_wid.clear()
        self._seam_order_map.clear()
        self.seam_labels_actor = None
        self.selected_seam_extra_actors.clear()
        self._env_orig_color.clear()

        self.plotter.clear()
        self.plotter.set_background('#0d1424', top='#18253e')
        self._setup_cad_lighting()
        self.plotter.add_axes(color='#cbd5e1')

        # 1. 车间地面与网格线（z = 0）
        floor = pv.Plane(center=(1.5, 0.0, -0.002), direction=(0, 0, 1), i_size=12.0, j_size=8.0, i_resolution=24, j_resolution=16)
        self.plotter.add_mesh(floor, color='#162033', show_edges=True, edge_color='#24334d', opacity=0.95)

        # 2. 工件高清 CAD（锐边法向拆分 + 特征轮廓线）及可选工作台/压块
        # 所有附属图元均在 workpiece_frame 局部系构建并绑定同一 user_matrix，确保 6-DoF 调位时整体刚性联动
        self.workpiece_actors.clear()
        self.workpiece_group_actors.clear()
        self._wp_cur_matrix.clear()
        cfg_wps = anim_builder.cfg.get('scene', {}).get('workpieces', {})

        for wid, wsum in plan.workpieces.items():
            M_wp = _pose_scale_matrix(
                wsum.T_map_workpiece.xyz_m, wsum.T_map_workpiece.rpy_deg, scale=float(getattr(wsum, 'scale', 1.0)),
            )
            self._wp_cur_matrix[wid] = M_wp
            grp: List[Any] = []

            body_p = os.path.normpath(os.path.join(assets_root, wsum.body_mesh))
            if os.path.isfile(body_p):
                wp_shaded, wp_edges = _prepare_crisp_cad_mesh(body_p, feature_angle=28.0)
                act = self.plotter.add_mesh(
                    wp_shaded,
                    color='#cbd5e1',
                    ambient=0.22,
                    diffuse=0.72,
                    specular=0.28,
                    specular_power=22.0,
                    smooth_shading=True,
                )
                act.user_matrix = M_wp
                self.workpiece_actors[wid] = act
                grp.append(act)
                if wp_edges is not None:
                    e_act = self.plotter.add_mesh(wp_edges, color='#1e293b', line_width=1.35, opacity=0.88)
                    e_act.user_matrix = M_wp
                    grp.append(e_act)

            # 仅当配置显式启用工作台且尺寸有效时绘制工作台（默认关闭，不产生多余方台）
            sx, sy, sz = wsum.stand_size_xyz_m
            stand_enabled = bool(cfg_wps.get(wid, {}).get('enable_workstand', False))
            if stand_enabled and sx > 1e-3 and sy > 1e-3 and sz > 1e-3:
                ox, oy = wsum.T_map_workpiece.xyz_m[0], wsum.T_map_workpiece.xyz_m[1]
                stand = pv.Box(bounds=(ox - 0.5 * sx, ox + 0.5 * sx, oy - 0.5 * sy, oy + 0.5 * sy, 0.0, sz))
                self.plotter.add_mesh(stand, color='#334155', opacity=0.88)

            # 若配置含压块，在 workpiece_frame 局部系构建并绑定 M_wp 同步随动
            for cl in wsum.clamps:
                cx, cy, cz = cl.center_wp_m
                dx, dy, dz = cl.size_xyz_m
                cbox = pv.Box(bounds=(cx - 0.5 * dx, cx + 0.5 * dx, cy - 0.5 * dy, cy + 0.5 * dy, cz - 0.5 * dz, cz + 0.5 * dz))
                c_act = self.plotter.add_mesh(cbox, color='#fb923c', opacity=0.95)
                c_act.user_matrix = M_wp
                grp.append(c_act)

            self.workpiece_group_actors[wid] = grp

        # 车间级环境障碍物（同时支持可调长宽高的障碍盒与上传的 3D 环境 CAD 网格，支持实时 6-DoF 调位）
        self.env_actors.clear()
        self.env_group_actors.clear()
        self._env_kind_by_id.clear()
        self._env_size_by_id.clear()
        self._add_env_obstacle_actors(assets_root, plan.environment_obstacles_map)

        # 3. 焊缝按真实世界 3D 圆柱管体 + VTK 深度偏移渲染（放大特写永不 Z-fighting 消失，且随工件 6-DoF 刚性同步）
        bucket_styles = {
            0: ('#00ff66', 0.0048, 0.82),   # 荧光绿：可达覆盖（直径 9.6 mm）
            1: ('#94a3b8', 0.0034, 0.62),   # 亮银灰：摆放/结构遮挡（直径 6.8 mm）
            2: ('#f472b6', 0.0048, 0.84),   # 亮品红：精配准相机视野遮挡
            3: ('#ff3b30', 0.0052, 0.86),   # 鲜亮红：机构/碰撞/重心/最小段不可达（直径 10.4 mm）
        }
        buckets_by_wp: Dict[str, Dict[int, List[np.ndarray]]] = {}
        for aud in plan.reachability_audit:
            wid = aud.workpiece_id
            pts_wp = np.asarray(aud.pts_wp_m, dtype=np.float64)
            pts_map = np.asarray(aud.pts_map_m, dtype=np.float64)
            if len(pts_wp) < 2:
                continue
            self._seam_wid[aud.seam_id] = wid
            self._seam_order_map[aud.seam_id] = int(aud.weld_order)
            self._seam_pts_wp[aud.seam_id] = pts_wp
            self._seam_pts_map[aud.seam_id] = pts_map if len(pts_map) == len(pts_wp) else pts_wp
            self._seam_centers[aud.seam_id] = np.mean(self._seam_pts_map[aud.seam_id], axis=0)
            wp_b = buckets_by_wp.setdefault(wid, {0: [], 1: [], 2: [], 3: []})
            codes = aud.point_state_codes if len(aud.point_state_codes) == len(pts_wp) else [0] * len(pts_wp)
            # 合并相邻同状态边为连续折线，使 3D 管体在拐角处圆润贯通
            edge_codes = [0 if (int(codes[k]) == 0 and int(codes[k + 1]) == 0) else max(int(codes[k]), int(codes[k + 1])) for k in range(len(pts_wp) - 1)]
            run_s = 0
            while run_s < len(edge_codes):
                rc = edge_codes[run_s]
                run_e = run_s + 1
                while run_e < len(edge_codes) and edge_codes[run_e] == rc:
                    run_e += 1
                wp_b.setdefault(rc, []).append(pts_wp[run_s:run_e + 1])
                run_s = run_e

        for wid, wp_b in buckets_by_wp.items():
            M_wp = self._wp_cur_matrix.get(wid, np.eye(4, dtype=np.float64))
            grp = self.workpiece_group_actors.setdefault(wid, [])
            for code, polylines in wp_b.items():
                if not polylines:
                    continue
                col, rad, amb = bucket_styles[code]
                t_mesh = _build_seam_tubes_mesh(polylines, radius=rad, n_sides=10)
                if t_mesh is None:
                    continue
                s_act = self.plotter.add_mesh(
                    t_mesh, color=col, ambient=amb, diffuse=0.45, specular=0.25, smooth_shading=True,
                )
                _apply_overlay_polygon_offset(s_act)
                s_act.user_matrix = M_wp
                grp.append(s_act)

        # 绘制 3D 焊缝浮动编号标签（#工艺序 Sxx，与左侧列表一一对应，可通过工具栏一键开关）
        self._rebuild_seam_labels(render=False)

        # 4. 焊接站位标记、朝向箭头与 2D 避障移动路线
        lbl_pts = []
        lbl_txts = []
        for st in plan.weld_stations:
            sx, sy, syaw = st.dog_pose_map_xyyaw
            disc = pv.Cylinder(center=(sx, sy, 0.012), direction=(0, 0, 1), radius=0.14, height=0.016, resolution=20)
            self.plotter.add_mesh(disc, color='#f97316', opacity=0.85)
            arr = pv.Arrow(start=(sx, sy, 0.03), direction=(math.cos(syaw), math.sin(syaw), 0.0), scale=0.35)
            self.plotter.add_mesh(arr, color='#fde047')
            lbl_pts.append([sx, sy, 0.12])
            lbl_txts.append(f'{st.exec_order}:{st.station_id}[{st.stance.value}]')

            if len(st.transit_from_prev_map_xy) >= 2:
                p3 = [[p[0], p[1], 0.025] for p in st.transit_from_prev_map_xy]
                self.plotter.add_mesh(_polyline_mesh(p3), color='#f59e0b', line_width=2.8)

        if lbl_pts:
            self.plotter.add_point_labels(
                np.asarray(lbl_pts, dtype=np.float64), lbl_txts,
                font_size=10, text_color='#fef08a', shape_color='#1e293b',
                shape_opacity=0.75, point_size=1, always_visible=False,
            )

        # 5. 加载机器狗 13 连杆、机械臂 7 连杆与焊枪/相机（兼容真实 CAD、脱敏占位与自定义上传替换）
        self._load_robot_actors(assets_root, anim_builder.cfg, anim_builder.torch_g)

        # 6. 动态图元：阶段二点云采集 3D 矩形相机视锥体 + 阶段三焊接电弧球 + 兼容线激光扇面
        self.laser_fan_mesh = pv.PolyData(
            np.zeros((3, 3), dtype=np.float64),
            faces=np.array([3, 0, 1, 2], dtype=np.int64),
        )
        self.laser_fan_actor = self.plotter.add_mesh(self.laser_fan_mesh, color='#ff2a2a', opacity=0.42, show_edges=True, edge_color='#ff6b6b')
        self.laser_fan_actor.SetVisibility(False)

        # 阶段二：5 顶点四棱锥 3D 相机视锥体（顶点 0=光心，1~4=成像平面四角）
        self.capture_frustum_mesh = pv.PolyData(
            np.zeros((5, 3), dtype=np.float64),
            faces=np.array([
                3, 0, 1, 2,
                3, 0, 2, 3,
                3, 0, 3, 4,
                3, 0, 4, 1,
                4, 1, 2, 3, 4,
            ], dtype=np.int64),
        )
        self.capture_frustum_actor = self.plotter.add_mesh(
            self.capture_frustum_mesh, color='#38bdf8', opacity=0.26, show_edges=True, edge_color='#7dd3fc', line_width=1.8,
        )
        self.capture_frustum_actor.SetVisibility(False)
        self.capture_target_actor = self.plotter.add_mesh(pv.Sphere(radius=0.018), color='#00f5ff')
        self.capture_target_actor.SetVisibility(False)

        # 阶段三：焊丝尖端焊接电弧光球
        self.weld_arc_actor = self.plotter.add_mesh(pv.Sphere(radius=0.022), color='#fbbf24', ambient=0.85, diffuse=0.4)
        self.weld_arc_actor.SetVisibility(False)

        # 7. 动态 3D 质心稳定图元（球、投影盘、重力垂线、支撑多边形、裕度线）
        self.com_sphere_actor = self.plotter.add_mesh(pv.Sphere(radius=0.052), color='#22c55e')
        self.com_proj_actor = self.plotter.add_mesh(pv.Cylinder(center=(0, 0, 0.015), direction=(0, 0, 1), radius=0.042, height=0.012), color='#22c55e')
        self.com_plumb_mesh = _polyline_mesh([[0, 0, 0], [0, 0, 0.5]])
        self.com_plumb_actor = self.plotter.add_mesh(self.com_plumb_mesh, color='#22c55e', line_width=3.5)
        self.com_poly_mesh = _polyline_mesh([[0, 0, 0.015]] * 5)
        self.com_poly_actor = self.plotter.add_mesh(self.com_poly_mesh, color='#22c55e', line_width=4.0)
        self.com_margin_mesh = _polyline_mesh([[0, 0, 0.018], [0.1, 0, 0.018]])
        self.com_margin_actor = self.plotter.add_mesh(self.com_margin_mesh, color='#fde047', line_width=4.5)

        self.scanned_line_actor = None
        self.welded_line_actor = None
        self.selected_seam_actor = None
        self._robot_loaded = True
        self.reset_overview()

    def apply_frame(self, frame: FrameState, kin_res: Dict[str, Any]) -> None:
        """按单帧状态刷新全部机器人刚体矩阵、激光扇面、已扫曲线与三色 3D 质心稳定图元。"""
        if not self._robot_loaded:
            return

        # 1. Q2B 13 连杆矩阵更新（支持自定义机身 CAD 偏置）
        q2b_tfs = compute_q2b_link_transforms(frame.dog6, frame.legs)
        dog_off = self._custom_hw_mats.get('dog')
        for key, T in q2b_tfs.items():
            act = self.q2b_actors.get(key)
            if act is not None:
                mat = (T @ dog_off) if (key == 'body' and dog_off is not None) else T
                act.user_matrix = _np4_to_vtk_mat(mat)

        # 2. JAKA Zu7 7 连杆 + 弯颈焊枪 + IL-PF170 矩阵更新
        links_map = kin_res['links_map']
        for lname, T in links_map.items():
            act = self.arm_actors.get(lname)
            if act is not None:
                act.user_matrix = _np4_to_vtk_mat(T)
        T6 = kin_res['T_map_6']
        if self.torch_actor is not None:
            t_off = self._custom_hw_mats.get('torch')
            self.torch_actor.user_matrix = _np4_to_vtk_mat(T6 @ t_off if t_off is not None else T6)
        if self.sensor_actor is not None:
            s_off = self._custom_hw_mats.get('sensor')
            self.sensor_actor.user_matrix = _np4_to_vtk_mat(T6 @ s_off if s_off is not None else T6)

        # 3a. 阶段二：点云采集 3D 矩形视锥体与目标特征点高亮
        if self.capture_frustum_actor is not None and self.capture_frustum_mesh is not None:
            if frame.capture_frustum_on and self.anim_builder is not None:
                T_sen = kin_res['T_map_sensor']
                o_s = T_sen[:3, 3]
                R_s = T_sen[:3, :3]
                wd = float(frame.capture_working_dist_m)
                hx = wd * math.tan(0.5 * self.anim_builder.torch_g.capture_fov_h_rad)
                hy = wd * math.tan(0.5 * self.anim_builder.torch_g.capture_fov_v_rad)
                c1 = o_s + R_s @ np.array([-hx, -hy, wd])
                c2 = o_s + R_s @ np.array([+hx, -hy, wd])
                c3 = o_s + R_s @ np.array([+hx, +hy, wd])
                c4 = o_s + R_s @ np.array([-hx, +hy, wd])
                self.capture_frustum_mesh.points[:] = np.vstack([o_s, c1, c2, c3, c4])
                self.capture_frustum_mesh.Modified()
                self.capture_frustum_actor.SetVisibility(True)
                if self.capture_target_actor is not None and frame.capture_target_map:
                    self.capture_target_actor.user_matrix = make_T(np.eye(3), frame.capture_target_map)
                    self.capture_target_actor.SetVisibility(True)
            else:
                self.capture_frustum_actor.SetVisibility(False)
                if self.capture_target_actor is not None:
                    self.capture_target_actor.SetVisibility(False)

        # 3b. 阶段三：焊接电弧球与动态高亮已焊焊道（橙金光柱）
        if self.weld_arc_actor is not None:
            if frame.weld_arc_on:
                tcp_p = kin_res['T_map_tcp'][:3, 3]
                self.weld_arc_actor.user_matrix = make_T(np.eye(3), tcp_p)
                self.weld_arc_actor.SetVisibility(True)
            else:
                self.weld_arc_actor.SetVisibility(False)

        if self.welded_line_actor is not None:
            self.plotter.remove_actor(self.welded_line_actor, render=False)
            self.welded_line_actor = None
        if len(frame.welded_pts_map) >= 2:
            m_wd = _build_seam_tubes_mesh([np.asarray(frame.welded_pts_map, dtype=np.float64)], radius=0.0068, n_sides=10)
            if m_wd is not None:
                self.welded_line_actor = self.plotter.add_mesh(
                    m_wd, color='#fb923c', ambient=0.90, diffuse=0.40, smooth_shading=True, render=False,
                )
                _apply_overlay_polygon_offset(self.welded_line_actor, -8.0, -8.0)

        # 3c. 兼容模式：IL-PF170 动态激光扇面
        if self.laser_fan_actor is not None and self.laser_fan_mesh is not None:
            if frame.laser_on and self.anim_builder is not None:
                T_sen = kin_res['T_map_sensor']
                o_s = T_sen[:3, 3]
                R_s = T_sen[:3, :3]
                sd = float(frame.scan_standoff_m)
                ha = self.anim_builder.torch_g.fov_half
                p_l = o_s + R_s @ np.array([0.0, -sd * math.sin(ha), sd * math.cos(ha)])
                p_r = o_s + R_s @ np.array([0.0, +sd * math.sin(ha), sd * math.cos(ha)])
                self.laser_fan_mesh.points[:] = np.vstack([o_s, p_l, p_r])
                self.laser_fan_mesh.Modified()
                self.laser_fan_actor.SetVisibility(True)
            else:
                self.laser_fan_actor.SetVisibility(False)

        # 4. 动态高亮当前已扫描焊缝曲线（亮青色 3D 管体）
        if self.scanned_line_actor is not None:
            self.plotter.remove_actor(self.scanned_line_actor, render=False)
            self.scanned_line_actor = None
        if len(frame.scanned_pts_map) >= 2:
            m_sc = _build_seam_tubes_mesh([np.asarray(frame.scanned_pts_map, dtype=np.float64)], radius=0.0066, n_sides=10)
            if m_sc is not None:
                self.scanned_line_actor = self.plotter.add_mesh(
                    m_sc, color='#00f5ff', ambient=0.90, diffuse=0.40, smooth_shading=True, render=False,
                )
                _apply_overlay_polygon_offset(self.scanned_line_actor, -8.0, -8.0)

        # 5. 三色 3D 质心稳定可视化
        com = kin_res['com']
        cx, cy, cz = com['com_world_m']
        st_col = {'STABLE': (0.13, 0.77, 0.37), 'WARN': (0.96, 0.62, 0.04), 'UNSTABLE': (0.94, 0.27, 0.27)}.get(com['status'], (0.13, 0.77, 0.37))

        if self.com_sphere_actor is not None:
            self.com_sphere_actor.user_matrix = make_T(np.eye(3), [cx, cy, cz])
            self.com_sphere_actor.GetProperty().SetColor(*st_col)
        if self.com_proj_actor is not None:
            self.com_proj_actor.user_matrix = make_T(np.eye(3), [cx, cy, 0.0])
            self.com_proj_actor.GetProperty().SetColor(*st_col)
        if self.com_plumb_mesh is not None and self.com_plumb_actor is not None:
            self.com_plumb_mesh.points[:] = np.array([[cx, cy, cz], [cx, cy, 0.015]], dtype=np.float64)
            self.com_plumb_mesh.Modified()
            self.com_plumb_actor.GetProperty().SetColor(*st_col)

        poly_pts = support_polygon_world((frame.dog6[0], frame.dog6[1], frame.dog6[3]), frame.poly_half_xy)
        poly_closed = [[p[0], p[1], 0.018] for p in poly_pts] + [[poly_pts[0][0], poly_pts[0][1], 0.018]]
        if self.com_poly_mesh is not None and self.com_poly_actor is not None:
            self.com_poly_mesh.points[:] = np.asarray(poly_closed, dtype=np.float64)
            self.com_poly_mesh.Modified()
            self.com_poly_actor.GetProperty().SetColor(*st_col)

        ne = com['nearest_edge_pt_map']
        if self.com_margin_mesh is not None:
            self.com_margin_mesh.points[:] = np.array([[cx, cy, 0.022], [ne[0], ne[1], 0.022]], dtype=np.float64)
            self.com_margin_mesh.Modified()

        self.plotter.render()

    def _rebuild_seam_labels(self, render: bool = True) -> None:
        """重建 3D 视窗中的焊缝浮动编号标签（#工艺序 Sxx），帮助快速对齐左侧列表与 3D 画面。"""
        if self.seam_labels_actor is not None:
            try:
                self.plotter.remove_actor(self.seam_labels_actor, render=False)
            except Exception:
                pass
            self.seam_labels_actor = None
        if not self._seam_labels_visible or not self._seam_centers:
            if render:
                self.plotter.render()
            return
        pts = []
        txts = []
        for sid, ctr in self._seam_centers.items():
            wid = self._seam_wid.get(sid)
            wp_act = self.workpiece_actors.get(wid) if wid else None
            if wp_act is not None and not wp_act.GetVisibility():
                continue
            pts.append([float(ctr[0]), float(ctr[1]), float(ctr[2]) + 0.030])
            txts.append(_short_seam_tag(sid, self._seam_order_map.get(sid, 0)))
        if pts:
            self.seam_labels_actor = self.plotter.add_point_labels(
                np.asarray(pts, dtype=np.float64),
                txts,
                font_size=9,
                text_color='#f8fafc',
                shape_color='#0f172a',
                shape_opacity=0.72,
                point_size=1,
                always_visible=False,
                render=False,
            )
        if render:
            self.plotter.render()

    def set_seam_labels_visible(self, visible: bool) -> None:
        """一键开关 3D 视窗中的全部焊缝编号浮动标签。"""
        self._seam_labels_visible = bool(visible)
        self._rebuild_seam_labels(render=True)

    def set_colliding_workpieces(self, colliding_ids: Sequence[str]) -> None:
        """实时将发生 3D 重叠碰撞的工件或障碍高亮为警示红，无碰撞时恢复清晰工业灰。"""
        cset = set(colliding_ids or [])
        self._colliding_ids = cset
        for wid, act in self.workpiece_actors.items():
            try:
                prop = act.GetProperty()
                if wid in cset:
                    prop.SetColor(0.97, 0.34, 0.34)
                    prop.SetAmbient(0.45)
                else:
                    prop.SetColor(0.796, 0.835, 0.882)
                    prop.SetAmbient(0.22)
            except Exception:
                pass
        for oid, act in self.env_actors.items():
            try:
                prop = act.GetProperty()
                if oid in cset:
                    prop.SetColor(0.97, 0.34, 0.34)
                else:
                    prop.SetColor(*_hex_to_rgb01(self._env_orig_color.get(oid, '#64748b')))
            except Exception:
                pass
        self.plotter.render()

    def _clear_selected_seam_extras(self) -> None:
        for act in self.selected_seam_extra_actors:
            try:
                self.plotter.remove_actor(act, render=False)
            except Exception:
                pass
        self.selected_seam_extra_actors.clear()

    def highlight_seam(self, seam_id: Optional[str]) -> None:
        """用高可见度亮黄粗 3D 管体 + 起止端点球 + 醒目浮标高亮指定焊缝（放大特写永不消失）。"""
        self._selected_seam_id = seam_id
        if self.selected_seam_actor is not None:
            self.plotter.remove_actor(self.selected_seam_actor, render=False)
            self.selected_seam_actor = None
        self._clear_selected_seam_extras()

        pts_map_for_callout: Optional[np.ndarray] = None
        if seam_id and seam_id in self._seam_pts_wp:
            pts_wp = self._seam_pts_wp[seam_id]
            wid = self._seam_wid.get(seam_id)
            M_wp = self._wp_cur_matrix.get(wid) if wid else None
            if len(pts_wp) >= 2:
                tube_m = _build_seam_tubes_mesh([pts_wp], radius=0.0080, n_sides=12)
                if tube_m is not None:
                    self.selected_seam_actor = self.plotter.add_mesh(
                        tube_m, color='#ffe600', ambient=0.95, diffuse=0.30, smooth_shading=True, render=False,
                    )
                    _apply_overlay_polygon_offset(self.selected_seam_actor, -10.0, -10.0)
                    if M_wp is not None:
                        self.selected_seam_actor.user_matrix = M_wp
                # 起止端点球（青=起点，亮黄=终点）绑定 M_wp 随工件刚性联动
                s_sph = self.plotter.add_mesh(pv.Sphere(radius=0.0125, center=pts_wp[0]), color='#00f5ff', ambient=0.9, render=False)
                e_sph = self.plotter.add_mesh(pv.Sphere(radius=0.0125, center=pts_wp[-1]), color='#ffe600', ambient=0.9, render=False)
                _apply_overlay_polygon_offset(s_sph, -10.0, -10.0)
                _apply_overlay_polygon_offset(e_sph, -10.0, -10.0)
                if M_wp is not None:
                    s_sph.user_matrix = M_wp
                    e_sph.user_matrix = M_wp
                self.selected_seam_extra_actors.extend([s_sph, e_sph])
                pts_map_for_callout = self._seam_pts_map.get(seam_id)
        elif seam_id and seam_id in self._seam_pts_map:
            pts = self._seam_pts_map[seam_id]
            if len(pts) >= 2:
                tube_m = _build_seam_tubes_mesh([pts], radius=0.0080, n_sides=12)
                if tube_m is not None:
                    self.selected_seam_actor = self.plotter.add_mesh(
                        tube_m, color='#ffe600', ambient=0.95, diffuse=0.30, smooth_shading=True, render=False,
                    )
                    _apply_overlay_polygon_offset(self.selected_seam_actor, -10.0, -10.0)
                pts_map_for_callout = pts

        # 选中焊缝专属置顶浮标（always_visible=True，无论视角如何旋转都不会被工件遮挡）
        if seam_id and pts_map_for_callout is not None and len(pts_map_for_callout) >= 1:
            ctr = np.mean(pts_map_for_callout, axis=0)
            ord_n = self._seam_order_map.get(seam_id, 0)
            badge = f'▶ #{ord_n} {seam_id}' if ord_n > 0 else f'▶ {seam_id}'
            lbl_act = self.plotter.add_point_labels(
                np.array([[float(ctr[0]), float(ctr[1]), float(ctr[2]) + 0.055]], dtype=np.float64),
                [badge],
                font_size=11,
                text_color='#0f172a',
                shape_color='#ffe600',
                shape_opacity=0.94,
                point_size=1,
                always_visible=True,
                render=False,
            )
            self.selected_seam_extra_actors.append(lbl_act)

        self.plotter.render()

    def reset_overview(self) -> None:
        """复位至俯斜全景视角（自动适配单工件或双工件中心）。"""
        if self.plan and self.plan.workpieces:
            centers = [w.T_map_workpiece.xyz_m for w in self.plan.workpieces.values()]
            cx = float(np.mean([c[0] for c in centers]))
            cy = float(np.mean([c[1] for c in centers]))
            span = 5.5 if len(centers) > 1 else 3.2
        else:
            cx, cy, span = 1.8, 0.0, 5.5
        self.plotter.camera_position = [(cx - 0.6 * span, cy - 0.95 * span, 0.72 * span), (cx, cy, 0.45), (0, 0, 1)]
        self.plotter.render()

    def set_top_view(self) -> None:
        """切换至俯视全局路线视角。"""
        if self.plan and self.plan.workpieces:
            centers = [w.T_map_workpiece.xyz_m for w in self.plan.workpieces.values()]
            cx = float(np.mean([c[0] for c in centers]))
            cy = float(np.mean([c[1] for c in centers]))
            h = 7.5 if len(centers) > 1 else 4.2
        else:
            cx, cy, h = 1.8, 0.0, 7.5
        self.plotter.camera_position = [(cx, cy - 0.01, h), (cx, cy, 0.35), (0, 1, 0)]
        self.plotter.render()

    def focus_seam(self, seam_id: str, station_xy: Optional[Sequence[float]] = None) -> None:
        """将 3D 相机平滑聚焦至选中焊缝及其精配准扫描区域。"""
        if seam_id not in self._seam_centers:
            return
        c = self._seam_centers[seam_id]
        if station_xy is not None:
            dx = float(station_xy[0]) - float(c[0])
            dy = float(station_xy[1]) - float(c[1])
            n = max(0.2, math.hypot(dx, dy))
            cam = (float(c[0]) + 1.35 * dx / n - 0.55 * dy / n, float(c[1]) + 1.35 * dy / n + 0.55 * dx / n, float(c[2]) + 1.10)
        else:
            cam = (float(c[0]) - 1.15, float(c[1]) - 1.25, float(c[2]) + 1.05)
        self.plotter.camera_position = [cam, (float(c[0]), float(c[1]), float(c[2])), (0, 0, 1)]
        self.plotter.render()

    def _add_env_obstacle_actors(self, assets_root: str, obstacles: Sequence[Dict[str, Any]]) -> None:
        """向 3D 视窗添加全部环境障碍物（障碍盒由单位立方体构建以支持 60 FPS 实时调整长宽高）。"""
        for idx, obs in enumerate(obstacles or []):
            oid = str(obs.get('obstacle_id') or f'env_obs_{idx + 1:02d}')
            kind = str(obs.get('kind') or ('mesh' if obs.get('mesh_path') else 'box'))
            col = str(obs.get('color_hex', '#64748b'))
            enabled = bool(obs.get('enabled', True))
            self._env_kind_by_id[oid] = kind
            self._env_orig_color[oid] = col
            grp: List[Any] = []
            if kind == 'mesh' and obs.get('mesh_path'):
                mp = os.path.normpath(os.path.join(assets_root, obs['mesh_path']))
                if not os.path.isfile(mp):
                    continue
                em_shaded, em_edges = _prepare_crisp_cad_mesh(mp, feature_angle=28.0)
                xyz = obs.get('xyz_m', obs.get('center_xyz_m', [0.0, 0.0, 0.0]))
                rpy = obs.get('rpy_deg', [0.0, 0.0, 0.0])
                sc = float(obs.get('scale', 1.0))
                M = _pose_scale_matrix(xyz, rpy, scale=sc)
                act = self.plotter.add_mesh(em_shaded, color=col, opacity=0.86, ambient=0.22, diffuse=0.72, smooth_shading=True)
                act.user_matrix = M
                act.SetVisibility(enabled)
                grp.append(act)
                if em_edges is not None:
                    e_act = self.plotter.add_mesh(em_edges, color='#1e293b', line_width=1.2)
                    e_act.user_matrix = M
                    e_act.SetVisibility(enabled)
                    grp.append(e_act)
                self._env_size_by_id[oid] = list(obs.get('size_xyz_m', [0.4, 0.4, 1.0]))
            else:
                sz = [float(v) for v in obs.get('size_xyz_m', [0.4, 0.4, 1.0])]
                self._env_size_by_id[oid] = sz
                unit_box = pv.Box(bounds=(-0.5, 0.5, -0.5, 0.5, -0.5, 0.5))
                xyz = obs.get('center_xyz_m', obs.get('xyz_m', [0.0, 0.0, 0.5]))
                rpy = obs.get('rpy_deg', [0.0, 0.0, 0.0])
                M = _pose_box_matrix(xyz, rpy, sz)
                act = self.plotter.add_mesh(unit_box, color=col, opacity=0.78, show_edges=True, edge_color='#0f172a', line_width=1.5)
                act.user_matrix = M
                act.SetVisibility(enabled)
                grp.append(act)
            if grp:
                self.env_actors[oid] = grp[0]
                self.env_group_actors[oid] = grp

    def _load_robot_actors(self, assets_root: str, cfg: Dict[str, Any], torch_g: BentTorchSensorModel) -> None:
        """加载机器狗、机械臂、焊枪与相机 3D 网格（支持脱敏占位目录与用户自定义上传 CAD 替换）。"""
        mesh_dirs = cfg.get('_hardware_mesh_dirs') or cfg.get('hardware_mesh_dirs') or {}
        q2b_rel = mesh_dirs.get('q2b_dir', 'assets/meshes/q2b')
        arm_rel = mesh_dirs.get('arm_dir', 'assets/meshes/jaka_zu7')
        custom = cfg.get('hardware_custom_cad') or {}
        self._custom_hw_mats.clear()

        self.q2b_actors.clear()
        q2b_dir = os.path.normpath(os.path.join(assets_root, q2b_rel))
        dog_custom = custom.get('dog') or {}
        custom_dog_p = os.path.normpath(os.path.join(assets_root, dog_custom['mesh_path'])) if dog_custom.get('mesh_path') else ''
        if custom_dog_p and os.path.isfile(custom_dog_p):
            self.q2b_actors['body'] = self.plotter.add_mesh(pv.read(custom_dog_p), color='#cbd5e1', smooth_shading=True)
            self._custom_hw_mats['dog'] = _pose_scale_matrix(
                dog_custom.get('xyz_m', [0, 0, 0]), dog_custom.get('rpy_deg', [0, 0, 0]), float(dog_custom.get('scale', 1.0)),
            )
        else:
            p_body = os.path.join(q2b_dir, 'q2b_body.stl')
            if os.path.isfile(p_body):
                self.q2b_actors['body'] = self.plotter.add_mesh(pv.read(p_body), color='#cbd5e1', smooth_shading=True)

        for pref, _, _ in LEG_PREFIXES:
            for part, col in (('hip', '#64748b'), ('thigh', '#334155'), ('calf', '#cbd5e1')):
                p = os.path.join(q2b_dir, f'q2b_{pref}_{part}.stl')
                if os.path.isfile(p):
                    self.q2b_actors[f'{pref}_{part}'] = self.plotter.add_mesh(pv.read(p), color=col, smooth_shading=True)

        self.arm_actors.clear()
        zu7_dir = os.path.normpath(os.path.join(assets_root, arm_rel))
        arm_colors = {
            'Link_0': '#94a3b8', 'Link_1': '#b91c1c', 'Link_2': '#e2e8f0',
            'Link_3': '#b91c1c', 'Link_4': '#e2e8f0', 'Link_5': '#b91c1c', 'Link_6': '#475569',
        }
        for lname, col in arm_colors.items():
            p = os.path.join(zu7_dir, f'{lname}.STL')
            if os.path.isfile(p):
                self.arm_actors[lname] = self.plotter.add_mesh(pv.read(p), color=col, smooth_shading=True)

        torch_m, sensor_m = self._build_torch_and_sensor_meshes(torch_g)
        t_custom = custom.get('torch') or {}
        t_custom_p = os.path.normpath(os.path.join(assets_root, t_custom['mesh_path'])) if t_custom.get('mesh_path') else ''
        if t_custom_p and os.path.isfile(t_custom_p):
            self.torch_actor = self.plotter.add_mesh(pv.read(t_custom_p), color='#d97706', metallic=0.45, roughness=0.35)
            self._custom_hw_mats['torch'] = _pose_scale_matrix(
                t_custom.get('xyz_m', [0, 0, 0]), t_custom.get('rpy_deg', [0, 0, 0]), float(t_custom.get('scale', 1.0)),
            )
        else:
            self.torch_actor = self.plotter.add_mesh(torch_m, color='#d97706', metallic=0.45, roughness=0.35)

        s_custom = custom.get('sensor') or {}
        s_custom_p = os.path.normpath(os.path.join(assets_root, s_custom['mesh_path'])) if s_custom.get('mesh_path') else ''
        if s_custom_p and os.path.isfile(s_custom_p):
            self.sensor_actor = self.plotter.add_mesh(pv.read(s_custom_p), color='#2563eb', metallic=0.25, roughness=0.4)
            self._custom_hw_mats['sensor'] = _pose_scale_matrix(
                s_custom.get('xyz_m', [0, 0, 0]), s_custom.get('rpy_deg', [0, 0, 0]), float(s_custom.get('scale', 1.0)),
            )
        else:
            self.sensor_actor = self.plotter.add_mesh(sensor_m, color='#2563eb', metallic=0.25, roughness=0.4)

    def load_workspace_preview(self, assets_root: str, ws_state: Dict[str, Any], cfg: Dict[str, Any]) -> None:
        """无规划结果或刚上传/调位 CAD 时，渲染带锐边轮廓与同步焊缝标注的 3D 交互预览。"""
        from core.kinematics_zu7 import Zu7Kinematics
        from core.q2b_posture import STANCE_MODES, make_station_transforms

        self.assets_root = assets_root
        self.plan = None
        self.anim_builder = None
        self._selected_seam_id = None
        self._seam_centers.clear()
        self._seam_pts_map.clear()
        self._seam_pts_wp.clear()
        self._seam_wid.clear()
        self._seam_order_map.clear()
        self.seam_labels_actor = None
        self.selected_seam_extra_actors.clear()
        self.workpiece_actors.clear()
        self.workpiece_group_actors.clear()
        self._wp_cur_matrix.clear()
        self.env_actors.clear()
        self.env_group_actors.clear()
        self._env_kind_by_id.clear()
        self._env_size_by_id.clear()
        self._env_orig_color.clear()

        self.plotter.clear()
        self.plotter.set_background('#0d1424', top='#18253e')
        self._setup_cad_lighting()
        self.plotter.add_axes(color='#cbd5e1')

        floor = pv.Plane(center=(1.5, 0.0, -0.002), direction=(0, 0, 1), i_size=12.0, j_size=8.0, i_resolution=24, j_resolution=16)
        self.plotter.add_mesh(floor, color='#162033', show_edges=True, edge_color='#24334d', opacity=0.95)

        for w in ws_state.get('workpieces', []):
            wid = w['workpiece_id']
            enabled = bool(w.get('enabled', True))
            M_wp = _pose_scale_matrix(w['xyz_m'], w['rpy_deg'], float(w.get('scale', 1.0)))
            self._wp_cur_matrix[wid] = M_wp
            grp: List[Any] = []

            body_p = os.path.normpath(os.path.join(assets_root, w['body_mesh']))
            if os.path.isfile(body_p):
                wp_shaded, wp_edges = _prepare_crisp_cad_mesh(body_p, feature_angle=28.0)
                act = self.plotter.add_mesh(
                    wp_shaded,
                    color='#cbd5e1',
                    ambient=0.22,
                    diffuse=0.72,
                    specular=0.28,
                    specular_power=22.0,
                    smooth_shading=True,
                )
                act.user_matrix = M_wp
                act.SetVisibility(enabled)
                self.workpiece_actors[wid] = act
                grp.append(act)
                if wp_edges is not None:
                    e_act = self.plotter.add_mesh(wp_edges, color='#1e293b', line_width=1.35, opacity=0.88)
                    e_act.user_matrix = M_wp
                    e_act.SetVisibility(enabled)
                    grp.append(e_act)

            # 同步渲染该工件在 workpiece_frame 下的全部 3D 焊缝管体（放大不消失，且随工件 6-DoF 调位同步移动）
            seam_polys: List[np.ndarray] = []
            for s_idx, s in enumerate(w.get('seams_preview_wp', []), start=1):
                pts_wp = np.asarray(s.get('pts_wp_m', []), dtype=np.float64)
                if len(pts_wp) < 2:
                    continue
                sid = str(s.get('seam_id', ''))
                if sid:
                    self._seam_wid[sid] = wid
                    self._seam_order_map[sid] = s_idx
                    self._seam_pts_wp[sid] = pts_wp
                    pts_h = np.hstack([pts_wp, np.ones((len(pts_wp), 1), dtype=np.float64)])
                    pts_m = (M_wp @ pts_h.T).T[:, :3]
                    self._seam_pts_map[sid] = pts_m
                    self._seam_centers[sid] = np.mean(pts_m, axis=0)
                seam_polys.append(pts_wp)
            if seam_polys:
                t_mesh = _build_seam_tubes_mesh(seam_polys, radius=0.0048, n_sides=10)
                if t_mesh is not None:
                    s_act = self.plotter.add_mesh(t_mesh, color='#fb923c', ambient=0.82, diffuse=0.45, smooth_shading=True)
                    _apply_overlay_polygon_offset(s_act)
                    s_act.user_matrix = M_wp
                    s_act.SetVisibility(enabled)
                    grp.append(s_act)

            # 仅显式开启工作台时才绘制
            sx, sy, sz = w.get('stand_size_xyz_m', [0.0, 0.0, 0.0])
            if w.get('enable_workstand', False) and sx > 1e-3 and sy > 1e-3 and sz > 1e-3:
                ox, oy = w['xyz_m'][0], w['xyz_m'][1]
                stand = pv.Box(bounds=(ox - 0.5 * sx, ox + 0.5 * sx, oy - 0.5 * sy, oy + 0.5 * sy, 0.0, sz))
                self.plotter.add_mesh(stand, color='#334155', opacity=0.82)

            self.workpiece_group_actors[wid] = grp

        self._add_env_obstacle_actors(assets_root, ws_state.get('environment_obstacles', []))
        self._rebuild_seam_labels(render=False)

        # 若服务端当前布局存在 3D 碰撞预警，立即在预览画面标红预警
        col_ids = set()
        for warn in ws_state.get('layout_warnings', []) or []:
            if warn.get('severity') == 'error':
                col_ids.update(warn.get('ids', []))
        if col_ids:
            self.set_colliding_workpieces(list(col_ids))

        kin = Zu7Kinematics.from_config(cfg)
        torch_g = BentTorchSensorModel(cfg, kin)
        self._load_robot_actors(assets_root, cfg, torch_g)

        start_pose = cfg['scene'].get('start_pose_map_xyyaw', [-0.7, 0.0, 0.0])
        sp = STANCE_MODES['stand']
        dog6 = [float(start_pose[0]), float(start_pose[1]), float(sp['z']), float(start_pose[2]), float(sp['pitch']), float(sp['roll'])]
        T_base, T_link0, _, _, _, legs, _ = make_station_transforms(
            start_pose, 'stand',
            cfg['robot']['dog_to_arm_xyz_m'],
            cfg['robot']['dog_to_arm_rpy_rad'],
            cfg['arm_model']['kinematics'].get('base_offset_m', [0.0, 0.0, 0.0]),
        )
        for key, T in compute_q2b_link_transforms(dog6, legs).items():
            act = self.q2b_actors.get(key)
            if act is not None:
                dog_off = self._custom_hw_mats.get('dog')
                act.user_matrix = _np4_to_vtk_mat(T @ dog_off if (key == 'body' and dog_off is not None) else T)
        home_q = np.radians(np.asarray(cfg['robot']['home_q_deg'], dtype=np.float64))
        links = kin.fk_links(home_q)
        for lname, Tl in links.items():
            act = self.arm_actors.get(lname)
            if act is not None:
                act.user_matrix = _np4_to_vtk_mat(T_link0 @ Tl)
        T6 = T_link0 @ links['Link_6']
        if self.torch_actor is not None:
            t_off = self._custom_hw_mats.get('torch')
            self.torch_actor.user_matrix = _np4_to_vtk_mat(T6 @ t_off if t_off is not None else T6)
        if self.sensor_actor is not None:
            s_off = self._custom_hw_mats.get('sensor')
            self.sensor_actor.user_matrix = _np4_to_vtk_mat(T6 @ s_off if s_off is not None else T6)

        self._robot_loaded = True
        self.reset_overview()

    def update_workpiece_preview_pose(self, wid: str, xyz_m: Sequence[float], rpy_deg: Sequence[float], scale: float = 1.0) -> None:
        """60 FPS 实时刷新工件本体、锐边轮廓线、全部 3D 焊缝管体、焊缝浮标与高亮焊缝的 6-DoF 位姿。"""
        grp = self.workpiece_group_actors.get(wid)
        if not grp:
            return
        M = _pose_scale_matrix(xyz_m, rpy_deg, scale=scale)
        self._wp_cur_matrix[wid] = M
        for act in grp:
            act.user_matrix = M
        # 同步刷新 3D 焊缝拾取索引，使移动后右键点击/聚焦焊缝与编号浮标依然准确同步
        for sid, swid in self._seam_wid.items():
            if swid == wid and sid in self._seam_pts_wp:
                pts_wp = self._seam_pts_wp[sid]
                pts_h = np.hstack([pts_wp, np.ones((len(pts_wp), 1), dtype=np.float64)])
                pts_m = (M @ pts_h.T).T[:, :3]
                self._seam_pts_map[sid] = pts_m
                self._seam_centers[sid] = np.mean(pts_m, axis=0)
        if self._seam_labels_visible:
            self._rebuild_seam_labels(render=False)
        if self._selected_seam_id and self._seam_wid.get(self._selected_seam_id) == wid:
            self.highlight_seam(self._selected_seam_id)
            return
        self.plotter.render()

    def update_env_preview_pose(
        self,
        oid: str,
        xyz_m: Sequence[float],
        rpy_deg: Sequence[float],
        scale: float = 1.0,
        size_xyz_m: Optional[Sequence[float]] = None,
        enabled: bool = True,
    ) -> None:
        """60 FPS 实时刷新环境障碍 CAD/盒体的 6-DoF 位姿、长宽高/缩放与可见性。"""
        grp = self.env_group_actors.get(oid)
        if not grp:
            return
        if self._env_kind_by_id.get(oid) == 'mesh':
            M = _pose_scale_matrix(xyz_m, rpy_deg, scale=scale)
        else:
            sz = list(size_xyz_m) if size_xyz_m is not None else self._env_size_by_id.get(oid, [0.4, 0.4, 1.0])
            self._env_size_by_id[oid] = sz
            M = _pose_box_matrix(xyz_m, rpy_deg, sz)
        for act in grp:
            act.user_matrix = M
            act.SetVisibility(bool(enabled))
        self.plotter.render()

    def close_plotter(self) -> None:
        """释放 VTK OpenGL 上下文，避免窗口退出时报段错误。"""
        try:
            self.plotter.close()
        except Exception:
            pass
