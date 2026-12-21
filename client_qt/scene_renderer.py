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

        # 可实时 6-DoF 调位预览的工件与环境障碍 Actor 字典
        self.workpiece_actors: Dict[str, Any] = {}
        self.env_actors: Dict[str, Any] = {}
        self._env_kind_by_id: Dict[str, str] = {}

        # 动态图元缓存（就地更新 points 与颜色，不反复创建销毁）
        self.laser_fan_mesh: Optional[pv.PolyData] = None
        self.laser_fan_actor: Any = None
        self.scanned_line_actor: Any = None
        self.selected_seam_actor: Any = None

        # 重心稳定性 3D 图元
        self.com_sphere_actor: Any = None
        self.com_proj_actor: Any = None
        self.com_plumb_mesh: Optional[pv.PolyData] = None
        self.com_plumb_actor: Any = None
        self.com_poly_mesh: Optional[pv.PolyData] = None
        self.com_poly_actor: Any = None
        self.com_margin_mesh: Optional[pv.PolyData] = None
        self.com_margin_actor: Any = None

        # 静态场景与焊缝拾取索引
        self._seam_centers: Dict[str, np.ndarray] = {}
        self._seam_pts_map: Dict[str, np.ndarray] = {}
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

    def load_scene(self, assets_root: str, plan: MissionPlan, anim_builder: MissionAnimationBuilder) -> None:
        """重建整个 3D 场景（地面、单/多工件、工装压块、站位、路线、焊缝、机器人与质心图元）。"""
        self.assets_root = assets_root
        self.plan = plan
        self.anim_builder = anim_builder
        self._selected_seam_id = None
        self._seam_centers.clear()
        self._seam_pts_map.clear()

        self.plotter.clear()
        self.plotter.set_background('#0d1424', top='#18253e')
        self.plotter.add_axes(color='#cbd5e1')

        # 1. 车间地面与网格线（z = 0）
        floor = pv.Plane(center=(1.5, 0.0, -0.002), direction=(0, 0, 1), i_size=12.0, j_size=8.0, i_resolution=24, j_resolution=16)
        self.plotter.add_mesh(floor, color='#162033', show_edges=True, edge_color='#24334d', opacity=0.95)

        # 2. 工件 STL（保持局部原点加载并通过 user_matrix 变换，支持 60 FPS 实时 6-DoF 调位预览）
        self.workpiece_actors.clear()
        for wid, wsum in plan.workpieces.items():
            body_p = os.path.normpath(os.path.join(assets_root, wsum.body_mesh))
            if os.path.isfile(body_p):
                wp_mesh = pv.read(body_p)
                act = self.plotter.add_mesh(wp_mesh, color='#94a3b8', metallic=0.35, roughness=0.45, smooth_shading=True)
                act.user_matrix = _pose_scale_matrix(
                    wsum.T_map_workpiece.xyz_m, wsum.T_map_workpiece.rpy_deg, scale=float(getattr(wsum, 'scale', 1.0)),
                )
                self.workpiece_actors[wid] = act

            # 内缩工装台
            sx, sy, sz = wsum.stand_size_xyz_m
            ox, oy = wsum.T_map_workpiece.xyz_m[0], wsum.T_map_workpiece.xyz_m[1]
            stand = pv.Box(bounds=(ox - 0.5 * sx, ox + 0.5 * sx, oy - 0.5 * sy, oy + 0.5 * sy, 0.0, sz))
            self.plotter.add_mesh(stand, color='#334155', opacity=0.88)

            # 随动定位压块（橙色醒目标识）
            for cl in wsum.clamps:
                cx, cy, cz = cl.center_map_m
                dx, dy, dz = cl.size_xyz_m
                cbox = pv.Box(bounds=(cx - 0.5 * dx, cx + 0.5 * dx, cy - 0.5 * dy, cy + 0.5 * dy, cz - 0.5 * dz, cz + 0.5 * dz))
                self.plotter.add_mesh(cbox, color='#fb923c', opacity=0.95)

        # 车间级环境障碍物（同时支持参数化障碍盒与上传的 3D 环境 CAD 网格，支持实时 6-DoF 调位）
        self.env_actors.clear()
        self._env_kind_by_id.clear()
        self._add_env_obstacle_actors(assets_root, plan.environment_obstacles_map)

        # 3. 焊缝分色渲染（按可达 / 摆放遮挡 / 相机视野遮挡 / 其他不可达）
        color_buckets: Dict[int, List[pv.PolyData]] = {0: [], 1: [], 2: [], 3: []}
        for aud in plan.reachability_audit:
            pts = np.asarray(aud.pts_map_m, dtype=np.float64)
            if len(pts) < 2:
                continue
            self._seam_pts_map[aud.seam_id] = pts
            self._seam_centers[aud.seam_id] = np.mean(pts, axis=0)
            codes = aud.point_state_codes if len(aud.point_state_codes) == len(pts) else [0] * len(pts)
            for k in range(len(pts) - 1):
                c0, c1 = int(codes[k]), int(codes[k + 1])
                code = 0 if (c0 == 0 and c1 == 0) else max(c0, c1)
                color_buckets.setdefault(code, []).append(_polyline_mesh(pts[k:k + 2]))

        bucket_colors = {
            0: ('#22c55e', 5.0),   # 亮绿：双重可达
            1: ('#64748b', 3.0),   # 暗灰：摆放/结构遮挡
            2: ('#e879f9', 5.0),   # 洋红：精配准相机视野遮挡
            3: ('#ef4444', 4.5),   # 亮红：其他不可达（IK/FCL/CoM/最小段）
        }
        for code, segs in color_buckets.items():
            if segs:
                col, lw = bucket_colors[code]
                self.plotter.add_mesh(pv.merge(segs), color=col, line_width=lw, render_lines_as_tubes=True)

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

        # 6. 动态 IL-PF170 红色激光扇面（单三角形，就地更新顶点）
        self.laser_fan_mesh = pv.PolyData(
            np.zeros((3, 3), dtype=np.float64),
            faces=np.array([3, 0, 1, 2], dtype=np.int64),
        )
        self.laser_fan_actor = self.plotter.add_mesh(self.laser_fan_mesh, color='#ff2a2a', opacity=0.42, show_edges=True, edge_color='#ff6b6b')
        self.laser_fan_actor.SetVisibility(False)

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

        # 3. IL-PF170 动态激光扇面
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

        # 4. 动态高亮当前已扫描焊缝曲线（亮青色）
        if self.scanned_line_actor is not None:
            self.plotter.remove_actor(self.scanned_line_actor, render=False)
            self.scanned_line_actor = None
        if len(frame.scanned_pts_map) >= 2:
            m_sc = _polyline_mesh(frame.scanned_pts_map)
            self.scanned_line_actor = self.plotter.add_mesh(
                m_sc, color='#00f5ff', line_width=8.5, render_lines_as_tubes=True, render=False,
            )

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

    def highlight_seam(self, seam_id: Optional[str]) -> None:
        """在 3D 视窗中用亮黄色粗管高亮指定焊缝。"""
        self._selected_seam_id = seam_id
        if self.selected_seam_actor is not None:
            self.plotter.remove_actor(self.selected_seam_actor, render=False)
            self.selected_seam_actor = None
        if seam_id and seam_id in self._seam_pts_map:
            pts = self._seam_pts_map[seam_id]
            if len(pts) >= 2:
                self.selected_seam_actor = self.plotter.add_mesh(
                    _polyline_mesh(pts), color='#facc15', line_width=9.0, render_lines_as_tubes=True, render=False,
                )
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
        """向 3D 视窗添加全部环境障碍物（同时支持上传的 3D CAD 网格与参数化障碍盒）。"""
        for idx, obs in enumerate(obstacles or []):
            oid = str(obs.get('obstacle_id') or f'env_obs_{idx + 1:02d}')
            kind = str(obs.get('kind') or ('mesh' if obs.get('mesh_path') else 'box'))
            col = str(obs.get('color_hex', '#64748b'))
            enabled = bool(obs.get('enabled', True))
            self._env_kind_by_id[oid] = kind
            if kind == 'mesh' and obs.get('mesh_path'):
                mp = os.path.normpath(os.path.join(assets_root, obs['mesh_path']))
                if not os.path.isfile(mp):
                    continue
                em = pv.read(mp)
                act = self.plotter.add_mesh(em, color=col, opacity=0.82, smooth_shading=True)
                xyz = obs.get('xyz_m', obs.get('center_xyz_m', [0.0, 0.0, 0.0]))
                rpy = obs.get('rpy_deg', [0.0, 0.0, 0.0])
                sc = float(obs.get('scale', 1.0))
                act.user_matrix = _pose_scale_matrix(xyz, rpy, scale=sc)
            else:
                dx, dy, dz = obs.get('size_xyz_m', [0.4, 0.4, 1.0])
                obox = pv.Box(bounds=(-0.5 * dx, 0.5 * dx, -0.5 * dy, 0.5 * dy, -0.5 * dz, 0.5 * dz))
                act = self.plotter.add_mesh(obox, color=col, opacity=0.72)
                xyz = obs.get('center_xyz_m', obs.get('xyz_m', [0.0, 0.0, 0.5]))
                rpy = obs.get('rpy_deg', [0.0, 0.0, 0.0])
                act.user_matrix = _pose_scale_matrix(xyz, rpy, scale=1.0)
            act.SetVisibility(enabled)
            self.env_actors[oid] = act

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
        """无规划结果或刚上传新 CAD 时，直接渲染可交互调位的 3D 场景预览。"""
        from core.kinematics_zu7 import Zu7Kinematics
        from core.q2b_posture import STANCE_MODES, make_station_transforms

        self.assets_root = assets_root
        self.plan = None
        self.anim_builder = None
        self._seam_centers.clear()
        self._seam_pts_map.clear()
        self.workpiece_actors.clear()
        self.env_actors.clear()
        self._env_kind_by_id.clear()

        self.plotter.clear()
        self.plotter.set_background('#0d1424', top='#18253e')
        self.plotter.add_axes(color='#cbd5e1')

        floor = pv.Plane(center=(1.5, 0.0, -0.002), direction=(0, 0, 1), i_size=12.0, j_size=8.0, i_resolution=24, j_resolution=16)
        self.plotter.add_mesh(floor, color='#162033', show_edges=True, edge_color='#24334d', opacity=0.95)

        for w in ws_state.get('workpieces', []):
            wid = w['workpiece_id']
            body_p = os.path.normpath(os.path.join(assets_root, w['body_mesh']))
            if os.path.isfile(body_p):
                act = self.plotter.add_mesh(pv.read(body_p), color='#94a3b8', metallic=0.35, roughness=0.45, smooth_shading=True)
                act.user_matrix = _pose_scale_matrix(w['xyz_m'], w['rpy_deg'], float(w.get('scale', 1.0)))
                act.SetVisibility(bool(w.get('enabled', True)))
                self.workpiece_actors[wid] = act
            sx, sy, sz = w.get('stand_size_xyz_m', [0.6, 0.5, 0.45])
            ox, oy = w['xyz_m'][0], w['xyz_m'][1]
            stand = pv.Box(bounds=(ox - 0.5 * sx, ox + 0.5 * sx, oy - 0.5 * sy, oy + 0.5 * sy, 0.0, sz))
            self.plotter.add_mesh(stand, color='#334155', opacity=0.82)

        self._add_env_obstacle_actors(assets_root, ws_state.get('environment_obstacles', []))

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
        """60 FPS 实时刷新指定工件在 3D 视窗中的 6-DoF 摆放位姿与缩放。"""
        act = self.workpiece_actors.get(wid)
        if act is not None:
            act.user_matrix = _pose_scale_matrix(xyz_m, rpy_deg, scale=scale)
            self.plotter.render()

    def update_env_preview_pose(
        self,
        oid: str,
        xyz_m: Sequence[float],
        rpy_deg: Sequence[float],
        scale: float = 1.0,
        enabled: bool = True,
    ) -> None:
        """60 FPS 实时刷新指定环境障碍 CAD/盒体在 3D 视窗中的 6-DoF 位姿、缩放与可见性。"""
        act = self.env_actors.get(oid)
        if act is not None:
            sc = scale if self._env_kind_by_id.get(oid) == 'mesh' else 1.0
            act.user_matrix = _pose_scale_matrix(xyz_m, rpy_deg, scale=sc)
            act.SetVisibility(bool(enabled))
            self.plotter.render()

    def close_plotter(self) -> None:
        """释放 VTK OpenGL 上下文，避免窗口退出时报段错误。"""
        try:
            self.plotter.close()
        except Exception:
            pass
