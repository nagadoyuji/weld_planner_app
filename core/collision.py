"""
================================================================================
文件：core/collision.py
用途：
  1. 17 部件精确 C++ FCL 碰撞检测（Zu7 STL 实测 8 胶囊 + 弯颈焊枪 7 部件 + IL-PF170
     2 部件，严格超集覆盖原 12 部件模型），检查工件网格、内缩工装台、随动定位压块、
     车间静态障碍、机器狗机身自碰与地面最小净空；
  2. 18 mm 3D 欧氏距离场（ESDF）一级极速粗筛与下界剪枝（所有最终导出位姿强制
     use_esdf_skip=False 100% 精确复检）；
  3. 英莱 IL-PF170 线激光 3 射线扇面遮挡检测（VTK vtkCellLocator 主后端，同时支持
     任意扫描工作距 standoff_m）；
  4. 跨平台兜底：Linux 测试服务器与 WSL2 默认启用原生 C++ python-fcl；若在无 FCL 的
     裸 Windows 本机离线直连模式运行，自动回退至 trimesh BVH 精确网格距离并在元数据
     显式标注 collision_backend。
================================================================================
"""
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import trimesh
from scipy.ndimage import distance_transform_edt

from .kinematics_zu7 import Zu7Kinematics
from .nav2d import pt_in_box
from .torch_sensor import BentTorchSensorModel
from .transforms import inv_T, unit

try:
    import fcl  # type: ignore
    HAS_FCL = True
except Exception:
    fcl = None
    HAS_FCL = False

try:
    from vtkmodules.vtkCommonCore import reference, vtkPoints  # type: ignore
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkCellLocator, vtkPolyData  # type: ignore
    from vtkmodules.vtkFiltersCore import vtkImplicitPolyDataDistance  # type: ignore
    from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray  # type: ignore
    HAS_VTK = True
except Exception:
    HAS_VTK = False


def get_collision_backend_name() -> str:
    """返回当前运行环境实际启用的碰撞几何引擎标识。"""
    return 'python-fcl' if HAS_FCL else 'trimesh-bvh'


def capsule_transform(p0: Sequence[float], p1: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, float]:
    """由端点 p0, p1 构造局部 +Z 沿胶囊轴的 (R_3x3, midpoint_3, length)。"""
    p0a = np.asarray(p0, dtype=np.float64)
    p1a = np.asarray(p1, dtype=np.float64)
    d = p1a - p0a
    L = float(np.linalg.norm(d))
    mid = 0.5 * (p0a + p1a)
    if L < 1e-6:
        return np.eye(3, dtype=np.float64), mid, 1e-4
    z = d / L
    ref = np.array([1.0, 0.0, 0.0]) if abs(float(z[0])) < 0.8 else np.array([0.0, 1.0, 0.0])
    x = unit(np.cross(ref, z))
    y = np.cross(z, x)
    return np.column_stack([x, y, z]), mid, L


def _build_fcl_bvh(mesh: trimesh.Trimesh):
    """将 trimesh 三角网格封装为 C++ FCL BVHModel CollisionObject。"""
    bvh = fcl.BVHModel()
    bvh.beginModel(len(mesh.vertices), len(mesh.faces))
    bvh.addSubModel(np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int32))
    bvh.endModel()
    return fcl.CollisionObject(bvh, fcl.Transform())


def _transform_mesh_to_map(mesh_path: str, T_map_wp: np.ndarray, scale: float = 1.0) -> trimesh.Trimesh:
    """加载局部 CAD 网格（STL/OBJ/PLY），应用缩放并刚体变换到 map 坐标系。"""
    loaded = trimesh.load(mesh_path, force='mesh')
    if isinstance(loaded, trimesh.Scene):
        mesh = trimesh.util.concatenate(list(loaded.geometry.values()))
    else:
        mesh = loaded.copy()
    if abs(float(scale) - 1.0) > 1e-9:
        mesh.apply_scale(float(scale))
    mesh.apply_transform(T_map_wp)
    return mesh


def _trimesh_to_vtk_polydata(combined_mesh: trimesh.Trimesh):
    """将 map 系 trimesh 零拷贝构建为 VTK vtkPolyData。"""
    verts = np.ascontiguousarray(combined_mesh.vertices, dtype=np.float64)
    faces = np.ascontiguousarray(combined_mesh.faces, dtype=np.int64)
    n_faces = len(faces)
    cells_flat = np.empty((n_faces, 4), dtype=np.int64)
    cells_flat[:, 0] = 3
    cells_flat[:, 1:] = faces

    pts = vtkPoints()
    pts.SetData(numpy_to_vtk(verts, deep=True))
    cells = vtkCellArray()
    cells.SetCells(n_faces, numpy_to_vtkIdTypeArray(cells_flat.ravel(), deep=True))

    pd = vtkPolyData()
    pd.SetPoints(pts)
    pd.SetPolys(cells)
    return pd


def _build_vtk_locator_from_trimesh(combined_mesh: trimesh.Trimesh):
    """直接将合并后的 map 系 trimesh（工件 + 压块 + 工装台 + 任意环境 CAD）转为 VTK 射线定位器。"""
    pd = _trimesh_to_vtk_polydata(combined_mesh)
    loc = vtkCellLocator()
    loc.SetDataSet(pd)
    loc.BuildLocator()
    return loc


class WorkpieceESDF:
    """基于工件网格 + 工装台 + 压块 + 车间障碍构建的 18 mm 3D 欧氏距离场。"""

    def __init__(self, mesh: trimesh.Trimesh, boxes: Sequence[Tuple[Sequence[float], Sequence[float]]], voxel: float = 0.018):
        self.voxel = float(voxel)
        pts = np.asarray(mesh.vertices, dtype=np.float64)
        all_min = pts.min(axis=0).copy()
        all_max = pts.max(axis=0).copy()
        for c, sz in boxes:
            ca, sa = np.asarray(c, dtype=np.float64), np.asarray(sz, dtype=np.float64)
            all_min = np.minimum(all_min, ca - 0.5 * sa)
            all_max = np.maximum(all_max, ca + 0.5 * sa)

        pad = 0.65
        self.origin = all_min - pad
        self.origin[2] = min(float(self.origin[2]), -0.05)
        hi = all_max + pad
        dims = np.ceil((hi - self.origin) / self.voxel).astype(int) + 1
        self.dims = tuple(int(v) for v in dims)
        occ = np.zeros(self.dims, dtype=bool)

        # 表面密集采样体素化（覆盖任意大三角面片）
        surf_pts, _ = trimesh.sample.sample_surface(mesh, 45000, seed=42)
        all_surf = np.vstack([pts, surf_pts])
        idx = np.floor((all_surf - self.origin) / self.voxel).astype(int)
        idx = np.clip(idx, 0, np.array(self.dims) - 1)
        occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True

        # 实心填充工装台、压块与车间静态障碍盒
        for c, sz in boxes:
            ca, sa = np.asarray(c, dtype=np.float64), np.asarray(sz, dtype=np.float64)
            i0 = np.clip(np.floor((ca - 0.5 * sa - self.origin) / self.voxel).astype(int), 0, np.array(self.dims) - 1)
            i1 = np.clip(np.ceil((ca + 0.5 * sa - self.origin) / self.voxel).astype(int), 0, np.array(self.dims) - 1)
            occ[i0[0]:i1[0] + 1, i0[1]:i1[1] + 1, i0[2]:i1[2] + 1] = True

        self.dist = distance_transform_edt(~occ).astype(np.float32) * float(self.voxel)

    def query_points(self, pts_world: np.ndarray) -> np.ndarray:
        """批量查询 3D 点集到最近障碍表面的下界距离（m）。"""
        p = np.asarray(pts_world, dtype=np.float64)
        idx = np.rint((p - self.origin) / self.voxel).astype(int)
        in_b = (
            (idx[:, 0] >= 0) & (idx[:, 0] < self.dims[0])
            & (idx[:, 1] >= 0) & (idx[:, 1] < self.dims[1])
            & (idx[:, 2] >= 0) & (idx[:, 2] < self.dims[2])
        )
        out = np.full(len(p), 0.60, dtype=np.float64)
        if np.any(in_b):
            ib = idx[in_b]
            out[in_b] = self.dist[ib[:, 0], ib[:, 1], ib[:, 2]]
        return out


def _point_to_box_dist_m(p: np.ndarray, c: np.ndarray, half: np.ndarray) -> float:
    """精确计算点 p 到轴对齐盒 (c, half) 的有符号外距（m，内部返回负值）。"""
    d = np.abs(p - c) - half
    outside = float(np.linalg.norm(np.maximum(d, 0.0)))
    inside = float(min(0.0, float(np.max(d))))
    return outside + inside


def _capsule_to_box_approx_m(p0: np.ndarray, p1: np.ndarray, r: float, c: np.ndarray, half: np.ndarray) -> float:
    """无 FCL 时的精确线段抽样到 AABB 最小间隙估计（m）。"""
    best = 1e9
    for t in (0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0):
        pt = p0 * (1.0 - t) + p1 * t
        d = _point_to_box_dist_m(pt, c, half) - r
        if d < best:
            best = d
    return best


def _segment_segment_dist_m(p0: np.ndarray, p1: np.ndarray, q0: np.ndarray, q1: np.ndarray) -> float:
    """精确解析计算 3D 两条线段 [p0, p1] 与 [q0, q1] 之间的最短欧氏距离（m）。"""
    u = p1 - p0
    v = q1 - q0
    w = p0 - q0
    a = float(np.dot(u, u))
    b = float(np.dot(u, v))
    c = float(np.dot(v, v))
    d = float(np.dot(u, w))
    e = float(np.dot(v, w))
    D = a * c - b * b
    eps = 1e-12

    if a <= eps and c <= eps:
        return float(np.linalg.norm(w))
    if a <= eps:
        t = max(0.0, min(1.0, e / c))
        return float(np.linalg.norm(p0 - (q0 + t * v)))
    if c <= eps:
        s = max(0.0, min(1.0, -d / a))
        return float(np.linalg.norm((p0 + s * u) - q0))

    if D < eps:
        sN, sD = 0.0, 1.0
        tN, tD = e, c
    else:
        sN = b * e - c * d
        tN = a * e - b * d
        sD = D
        tD = D
        if sN < 0.0:
            sN = 0.0
            tN = e
            tD = c
        elif sN > sD:
            sN = sD
            tN = e + b
            tD = c

    if tN < 0.0:
        tN = 0.0
        if -d < 0.0:
            sN = 0.0
        elif -d > a:
            sN = sD
        else:
            sN = -d
            sD = a
    elif tN > tD:
        tN = tD
        if (-d + b) < 0.0:
            sN = 0.0
        elif (-d + b) > a:
            sN = sD
        else:
            sN = -d + b
            sD = a

    sc = 0.0 if abs(sN) < eps else (sN / sD)
    tc = 0.0 if abs(tN) < eps else (tN / tD)
    diff = w + sc * u - tc * v
    return float(np.linalg.norm(diff))


def build_self_collision_pairs(arm_capsules: Sequence[Tuple[Any, ...]], sensor_enabled: bool = True) -> List[Tuple[str, str]]:
    """构造运动链内部全部非相邻自碰撞检测对（末端焊枪/相机 ↔ 机械臂连杆，及臂非相邻连杆）。

    设计依据：
      - 末端工具固定在 Link_6 法兰上，其中 flange_plate 与 ext_bracket_clamp 直接贴合 Link_6；
        其余末端部件（尤其向后反伸 125 mm 的 wire_cable 与外挂凸侧的 sensor_box/sensor_bracket）
        均需对 Link_1 ~ Link_6 全检；ext_bracket_clamp 对 Link_1 ~ Link_5 全检；
      - 机械臂自身仅检查关节间隔 >= 2 的非相邻连杆（避免跳过连接轴承的合法接触误报）。
    """
    arm_by_idx: Dict[int, List[str]] = {}
    for cap in arm_capsules:
        cname, lname = cap[0], cap[1]
        try:
            idx = int(str(lname).split('_')[-1])
        except ValueError:
            idx = 0
        arm_by_idx.setdefault(idx, []).append(cname)

    tool_vs_1to5 = ['torch_nozzle', 'neck_arc_1', 'neck_arc_2', 'wire_cable', 'collision_sensor', 'ext_bracket_clamp']
    tool_vs_6 = ['torch_nozzle', 'neck_arc_1', 'neck_arc_2', 'wire_cable', 'collision_sensor']
    if sensor_enabled:
        tool_vs_1to5.extend(['sensor_bracket', 'sensor_box'])
        tool_vs_6.extend(['sensor_bracket', 'sensor_box'])

    pairs: List[Tuple[str, str]] = []
    # 1. 优先排列最易干涉的对（wire_cable / sensor_box ↔ Link_3/Link_4/Link_2），加速 early_stop
    priority_arm_order = (4, 3, 2, 5, 1)
    for tname in tool_vs_1to5:
        for li in priority_arm_order:
            for aname in arm_by_idx.get(li, []):
                pairs.append((tname, aname))
    for tname in tool_vs_6:
        for aname in arm_by_idx.get(6, []):
            pairs.append((tname, aname))

    # 2. 机械臂自身非相邻连杆自碰（|i - j| >= 2）
    idxs = sorted(arm_by_idx.keys())
    for i_pos, li in enumerate(idxs):
        for lj in idxs[i_pos + 1:]:
            if abs(lj - li) < 2:
                continue
            for ai in arm_by_idx[li]:
                for aj in arm_by_idx[lj]:
                    pairs.append((ai, aj))
    return pairs


class SelfCollisionChecker:
    """轻量零网格加载的「机械臂 + 焊枪 + 相机」内部自碰撞精确检测器（供规划与动画过渡共用）。"""

    def __init__(self, cfg: Dict[str, Any], kin: Zu7Kinematics, torch_g: BentTorchSensorModel):
        self.kin = kin
        self.torch_g = torch_g
        self.min_clr_mm = float(cfg['collision']['min_fcl_clearance_mm'])
        self.arm_capsules = [
            (
                cap['name'],
                cap['link'],
                np.asarray(cap['p0'], dtype=np.float64),
                np.asarray(cap['p1'], dtype=np.float64),
                float(cap['radius_m']),
            )
            for cap in cfg['arm_model']['collision_capsules']
        ]
        self.self_pairs = build_self_collision_pairs(self.arm_capsules, sensor_enabled=torch_g.sensor_enabled)

    def check_q(
        self,
        q_arm: Sequence[float],
        min_clr_mm: Optional[float] = None,
        is_scan: bool = True,
        early_stop: bool = False,
    ) -> Tuple[bool, float, Tuple[str, str]]:
        """检测给定 6 轴关节角是否存在任何内部自碰撞，返回 (collision, min_clearance_mm, min_pair)。"""
        gate_mm = self.min_clr_mm if min_clr_mm is None else float(min_clr_mm)
        links = self.kin.fk_links(q_arm)
        T6 = links['Link_6']
        R6, p6 = T6[:3, :3], T6[:3, 3]
        asm = self.torch_g

        Tc = T6 @ asm.T_6_clutch
        Rc, pc = Tc[:3, :3], Tc[:3, 3]
        Tn = T6 @ asm.T_6_noz
        Rn, pn = Tn[:3, :3], Tn[:3, 3]
        Ts = T6 @ asm.T_6_sensor_box
        Ts_inv = inv_T(Ts)
        sbox_half = 0.5 * asm.sensor_box
        sbox_br = float(np.linalg.norm(sbox_half))

        def f6(v: Sequence[float]) -> np.ndarray:
            return R6 @ np.asarray(v, dtype=np.float64) + p6

        noz_end = max(
            asm.exit_l + 0.010,
            (asm.noz_total - asm.stick_l - asm.noz_r) if is_scan else (asm.noz_total - asm.tip_exempt),
        )
        caps: Dict[str, Tuple[np.ndarray, np.ndarray, float, np.ndarray, float]] = {}

        def _add_cap(nm: str, a: np.ndarray, b: np.ndarray, r: float) -> None:
            mid = 0.5 * (a + b)
            br = 0.5 * float(np.linalg.norm(b - a)) + float(r)
            caps[nm] = (a, b, float(r), mid, br)

        _add_cap('torch_nozzle', pn, pn + Rn @ np.array([0.0, 0.0, noz_end]), asm.noz_r)
        _add_cap('neck_arc_2', pc + Rc @ asm.arc_mid_in_clutch, pc + Rc @ asm.arc_end_in_clutch, asm.neck_r)
        _add_cap('neck_arc_1', pc, pc + Rc @ asm.arc_mid_in_clutch, asm.neck_r)
        _add_cap('wire_cable', f6(asm.cable_p0), f6(asm.cable_p1), asm.cable_r)
        _add_cap('collision_sensor', f6((asm.off_x, 0.0, asm.clutch_front_z - asm.clutch_len)), pc, asm.clutch_r)
        _add_cap('ext_bracket_clamp', f6((asm.off_x, 0.0, 0.022)), f6((asm.off_x, 0.0, asm.brk_z + 0.015)), 0.026)
        if asm.sensor_enabled:
            _add_cap('sensor_bracket', pc + Rc @ asm.arc_mid_in_clutch, Ts[:3, 3], asm.bracket_r)
        for cname, lname, p0l, p1l, rad in self.arm_capsules:
            Tl = links[lname]
            _add_cap(cname, Tl[:3, :3] @ p0l + Tl[:3, 3], Tl[:3, :3] @ p1l + Tl[:3, 3], rad)

        min_mm = 1e9
        min_pair = ('none', 'none')
        for na, nb in self.self_pairs:
            if na == 'sensor_box' or nb == 'sensor_box':
                other = nb if na == 'sensor_box' else na
                p0, p1, rad, mid, br = caps[other]
                if float(np.linalg.norm(Ts[:3, 3] - mid)) - (sbox_br + br) > min(min_mm, gate_mm + 5.0) * 1e-3 and early_stop:
                    continue
                p0_loc = Ts_inv[:3, :3] @ p0 + Ts_inv[:3, 3]
                p1_loc = Ts_inv[:3, :3] @ p1 + Ts_inv[:3, 3]
                d_mm = _capsule_to_box_approx_m(p0_loc, p1_loc, rad, np.zeros(3), sbox_half) * 1000.0
            else:
                a0, a1, ra, ma, bra = caps[na]
                b0, b1, rb, mb, brb = caps[nb]
                if float(np.linalg.norm(ma - mb)) - (bra + brb) > min(min_mm, gate_mm + 5.0) * 1e-3 and early_stop:
                    continue
                d_mm = (_segment_segment_dist_m(a0, a1, b0, b1) - (ra + rb)) * 1000.0

            if d_mm < min_mm:
                min_mm = d_mm
                min_pair = (na, nb)
            if early_stop and d_mm < gate_mm:
                return True, round(float(d_mm), 3), min_pair
        return bool(min_mm < gate_mm), round(float(min_mm), 3), min_pair


class ComponentCollisionAuditor:
    """JAKA Zu7 + 35° 弯颈焊枪 + IL-PF170 17 部件精确碰撞与 FOV 审查器。"""

    def __init__(
        self,
        wid: str,
        cfg: Dict[str, Any],
        kin: Zu7Kinematics,
        torch_g: BentTorchSensorModel,
        build_esdf: bool = True,
    ):
        self.wid = wid
        self.cfg = cfg
        self.kin = kin
        self.torch_g = torch_g
        self.backend = get_collision_backend_name()

        we = cfg['_wp_derived'][wid]
        self.we = we
        self.mesh_map = _transform_mesh_to_map(we['body_mesh_abs'], we['T_map_wp'], scale=float(we.get('scale', 1.0)))

        # 汇总静态盒子障碍：可选工装台 + 工件随动压块 + 车间级固定障碍（支持 box 与上传的 3D 环境 CAD mesh）
        self.static_boxes: List[Tuple[str, np.ndarray, np.ndarray]] = []
        st_sz = we.get('stand_size_xyz_m', [0.0, 0.0, 0.0])
        if we.get('enable_workstand', False) and st_sz[0] > 1e-3 and st_sz[1] > 1e-3 and st_sz[2] > 1e-3:
            st_c = [we['xyz_m'][0], we['xyz_m'][1], 0.5 * st_sz[2]]
            self.static_boxes.append(
                ('workstand', np.asarray(st_c, dtype=np.float64), np.asarray(st_sz, dtype=np.float64))
            )
        for cl in we['clamps']:
            self.static_boxes.append((
                f"clamp:{cl['name']}",
                np.asarray(cl['center_map_m'], dtype=np.float64),
                np.asarray(cl['size_xyz_m'], dtype=np.float64),
            ))

        self.env_meshes_map: List[Tuple[str, trimesh.Trimesh]] = []
        self.oriented_box_entries: List[Tuple[str, np.ndarray, np.ndarray]] = []
        env_derived = cfg.get('_env_derived')
        if env_derived is not None:
            for obs in env_derived:
                if not obs.get('enabled', True):
                    continue
                oname = f"env:{obs.get('name', obs['obstacle_id'])}"
                if obs['kind'] == 'mesh' and obs.get('mesh_path_abs'):
                    em = _transform_mesh_to_map(obs['mesh_path_abs'], obs['T_map_obs'], scale=float(obs.get('scale', 1.0)))
                    self.env_meshes_map.append((oname, em))
                else:
                    sz = np.asarray(obs['size_xyz_m'], dtype=np.float64)
                    T_obs = np.asarray(obs['T_map_obs'], dtype=np.float64)
                    self.oriented_box_entries.append((oname, T_obs, sz))
                    # 若几乎无旋转则同时纳入快速 box 列表；有旋转则以精确三角盒并入碰撞网格
                    if float(np.max(np.abs(obs.get('rpy_deg', [0.0, 0.0, 0.0])))) < 1e-3:
                        self.static_boxes.append((oname, T_obs[:3, 3].copy(), sz))
                    else:
                        bm = trimesh.creation.box(extents=sz, transform=T_obs)
                        self.env_meshes_map.append((oname, bm))
        else:
            for obs in cfg['scene'].get('environment_obstacles_map', []) or []:
                if not obs.get('enabled', True):
                    continue
                self.static_boxes.append((
                    f"env:{obs['name']}",
                    np.asarray(obs['center_xyz_m'], dtype=np.float64),
                    np.asarray(obs['size_xyz_m'], dtype=np.float64),
                ))

        # 合并工件网格与所有上传的环境 CAD 网格（供 ESDF、trimesh 回退与 VTK 激光遮挡共用）
        combined_meshes = [self.mesh_map] + [m for _, m in self.env_meshes_map]
        self.combined_mesh_map = trimesh.util.concatenate(combined_meshes) if len(combined_meshes) > 1 else self.mesh_map

        # 1. 构建精确几何碰撞后端（主：C++ python-fcl；备：trimesh BVH）
        self.env_fcl_objs: List[Tuple[str, Any]] = []
        if HAS_FCL:
            for oname, c, sz in self.static_boxes:
                self.env_fcl_objs.append((
                    oname,
                    fcl.CollisionObject(fcl.Box(float(sz[0]), float(sz[1]), float(sz[2])), fcl.Transform(c)),
                ))
            self.env_fcl_objs.append(('workpiece', _build_fcl_bvh(self.mesh_map)))
            for oname, em in self.env_meshes_map:
                self.env_fcl_objs.append((oname, _build_fcl_bvh(em)))
            self.dist_req = fcl.DistanceRequest(enable_nearest_points=False)
            self.col_req = fcl.CollisionRequest(num_max_contacts=1)
        else:
            # 裸 Windows 无 FCL 时的 C++ 精确有符号距离回退（优先 VTK，无需 rtree；否则 cKDTree）
            self._vtk_sdist = None
            self._kdtree_pts = None
            if HAS_VTK:
                ipd = vtkImplicitPolyDataDistance()
                ipd.SetInput(_trimesh_to_vtk_polydata(self.combined_mesh_map))
                self._vtk_sdist = ipd
            else:
                from scipy.spatial import cKDTree
                surf_pts, _ = trimesh.sample.sample_surface(self.combined_mesh_map, 30000, seed=42)
                self._kdtree_pts = cKDTree(np.vstack([self.combined_mesh_map.vertices, surf_pts]))

        # 2. 解析 Zu7 8 个连杆胶囊配置（零硬编码）并预构建内部自碰撞检测对
        self.arm_capsules = []
        for cap in cfg['arm_model']['collision_capsules']:
            self.arm_capsules.append((
                cap['name'],
                cap['link'],
                np.asarray(cap['p0'], dtype=np.float64),
                np.asarray(cap['p1'], dtype=np.float64),
                float(cap['radius_m']),
                bool(cap.get('check_dog', True)),
            ))
        self.self_pairs = build_self_collision_pairs(self.arm_capsules, sensor_enabled=torch_g.sensor_enabled)

        # 3. 机器狗机身 FCL 盒、禁入正下方区域与门禁参数
        self.dog_box_sz = np.asarray(cfg['robot']['dog_body_box_size_m'], dtype=np.float64)
        self.dog_box_center = np.asarray(cfg['robot']['dog_body_box_center_xyz_m'], dtype=np.float64)
        self.min_clr_mm = float(cfg['collision']['min_fcl_clearance_mm'])
        self.min_ground_m = float(cfg['collision']['min_ground_clearance_m'])

        # 严禁机械臂/焊枪/传感器钻入任意工件或架空环境障碍物正下方投影区
        self.no_under_zones: List[Tuple[str, Tuple[float, float, float, float, float], float]] = []
        active_wids = list(cfg['scene'].get('workpiece_order', [wid]))
        for w_id in active_wids:
            w_ent = cfg.get('_wp_derived', {}).get(w_id)
            if w_ent is None:
                continue
            w_obb = w_ent.get('wp_obb')
            w_z = float(w_ent.get('z_bounds_map', (w_ent.get('wp_z', 0.0), 1.0))[0])
            if w_obb is not None and w_z > 0.03:
                self.no_under_zones.append((f'workpiece:{w_id}', w_obb, w_z))
        for obs in cfg.get('_env_derived', []) or []:
            if not obs.get('enabled', True):
                continue
            o_obb = obs.get('obb_2d')
            o_z = float(obs.get('z_bounds_map', (0.0, 1.0))[0])
            if o_obb is not None and o_z > 0.03:
                self.no_under_zones.append((f"env:{obs.get('obstacle_id', 'obs')}", o_obb, o_z))

        # 4. 3D ESDF 快速粗筛场（含全部上传的环境 CAD 网格）
        esdf_vox = float(cfg['collision'].get('esdf_voxel_m', 0.018))
        raw_boxes = [(c, sz) for _, c, sz in self.static_boxes]
        self.esdf = WorkpieceESDF(self.combined_mesh_map, raw_boxes, voxel=esdf_vox) if build_esdf else None

        # 5. IL-PF170 射线遮挡定位器（工件 + 工装台 + 压块 + 全部已启用环境 CAD，主 VTK / 备 trimesh）
        fov_boxes = raw_boxes if cfg['precision_scan'].get('fov_check_clamps', True) else [
            (c, sz) for n, c, sz in self.static_boxes if not n.startswith('clamp:')
        ]
        box_meshes = [
            trimesh.creation.box(extents=sz, transform=np.vstack([np.hstack([np.eye(3), c.reshape(3, 1)]), [0, 0, 0, 1]]))
            for c, sz in fov_boxes
        ]
        fov_combined = trimesh.util.concatenate([self.combined_mesh_map] + box_meshes) if box_meshes else self.combined_mesh_map
        self.vtk_loc = _build_vtk_locator_from_trimesh(fov_combined) if HAS_VTK else None
        self.ray_mesh = None if HAS_VTK else fov_combined

        n_rays = max(1, int(torch_g.fov_sample_rays))
        self.fov_ray_angles = [0.0] if n_rays == 1 else list(np.linspace(-torch_g.fov_half, torch_g.fov_half, n_rays))

    def check_sensor_fov(self, T_map_sensor: np.ndarray, standoff_m: Optional[float] = None) -> Tuple[bool, int]:
        """检测给定 map 系 IL-PF170 发射窗位姿在指定工作距下的激光扇面遮挡状态。"""
        asm = self.torch_g
        if not asm.sensor_enabled:
            return True, 0
        sd = float(asm.sd if standoff_m is None else standoff_m)
        o_sen = T_map_sensor[:3, 3]
        R_sen = T_map_sensor[:3, :3]
        blocked = 0

        if self.vtk_loc is not None:
            t_ref, sub_ref = reference(0.0), reference(0)
            xh, pc = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
            for ang_y in self.fov_ray_angles:
                d_local = np.array([0.0, math.sin(ang_y), math.cos(ang_y)], dtype=np.float64)
                d_w = R_sen @ d_local
                # 中心射线检测至焊根上方 15 mm；±fov 侧向射线考虑 90° 角焊缝坡口自升高度
                # (sd * |sin(ang_y)| + 12 mm)，避免将待测角焊缝自身侧壁误判为外部遮挡
                groove_clear = 0.015 if abs(ang_y) < 1e-4 else (sd * abs(math.sin(ang_y)) + 0.012)
                ray_end_d = max(0.025, sd - groove_clear)
                p_start = o_sen + 0.012 * d_w
                p_end = o_sen + ray_end_d * d_w
                if self.vtk_loc.IntersectWithLine(p_start, p_end, 1e-6, t_ref, xh, pc, sub_ref) != 0:
                    blocked += 1
        else:
            origins = []
            dirs = []
            ray_lens = []
            for ang_y in self.fov_ray_angles:
                d_w = R_sen @ np.array([0.0, math.sin(ang_y), math.cos(ang_y)], dtype=np.float64)
                groove_clear = 0.015 if abs(ang_y) < 1e-4 else (sd * abs(math.sin(ang_y)) + 0.012)
                origins.append(o_sen + 0.012 * d_w)
                dirs.append(d_w)
                ray_lens.append(max(0.025, sd - groove_clear) - 0.012)
            locs, idx_ray, _ = self.ray_mesh.ray.intersects_location(
                ray_origins=np.asarray(origins),
                ray_directions=np.asarray(dirs),
                multiple_hits=True,
            )
            hit_rays = set()
            for loc, ri in zip(locs, idx_ray):
                ri_i = int(ri)
                if float(np.linalg.norm(loc - origins[ri_i])) <= ray_lens[ri_i]:
                    hit_rays.add(ri_i)
            blocked = len(hit_rays)

        return (blocked <= asm.fov_max_blocked_rays), blocked

    def fast_esdf_prefilter(
        self,
        T_map_link0: np.ndarray,
        T_base_inv: np.ndarray,
        links: Dict[str, np.ndarray],
        tol_m: float = -0.018,
    ) -> bool:
        """阶段一微秒级 ESDF + 地面 + 狗背碰撞盒预筛（仅剔除明显穿模，严禁误杀合法解）。"""
        if self.esdf is None:
            return True
        R0, t0 = T_map_link0[:3, :3], T_map_link0[:3, 3]
        T_map_6 = T_map_link0 @ links['Link_6']
        R6, p6 = T_map_6[:3, :3], T_map_6[:3, 3]
        asm = self.torch_g
        T_map_clutch = T_map_6 @ asm.T_6_clutch
        T_map_noz = T_map_6 @ asm.T_6_noz
        T_map_sbox = T_map_6 @ asm.T_6_sensor_box

        Tl2 = links['Link_2']
        Tl3 = links['Link_3']
        Tl5 = links['Link_5']

        pts = np.array([
            R0 @ (Tl2[:3, :3] @ np.array([0.22, 0.0, -0.144]) + Tl2[:3, 3]) + t0,
            R0 @ (Tl3[:3, :3] @ np.array([0.16, 0.0, -0.002]) + Tl3[:3, 3]) + t0,
            R0 @ Tl5[:3, 3] + t0,
            R6 @ np.array([asm.off_x, 0.0, asm.brk_z]) + p6,
            R6 @ np.array([asm.off_x, 0.0, asm.clutch_front_z - 0.5 * asm.clutch_len]) + p6,
            R6 @ (0.5 * (asm.cable_p0 + asm.cable_p1)) + p6,
            T_map_clutch[:3, :3] @ asm.arc_mid_in_clutch + T_map_clutch[:3, 3],
            T_map_noz[:3, 3] + T_map_noz[:3, 2] * 0.028,
            T_map_sbox[:3, 3],
        ], dtype=np.float64)
        rads = np.array([0.045, 0.035, 0.040, 0.025, asm.clutch_r, asm.cable_r, asm.neck_r, asm.noz_r, 0.032], dtype=np.float64)

        if np.any(pts[:, 2] - rads < 0.0):
            return False
        if self.no_under_zones:
            for pt_w, r_w in zip(pts, rads):
                pz = float(pt_w[2])
                for _, z_obb, z_bot in self.no_under_zones:
                    if pz < z_bot - 0.008 and pt_in_box(float(pt_w[0]), float(pt_w[1]), z_obb, margin=max(0.0, float(r_w) - 0.005)):
                        return False
        if np.any(self.esdf.query_points(pts) - rads < tol_m):
            return False

        Rb_inv, tb_inv = T_base_inv[:3, :3], T_base_inv[:3, 3]
        pts_b = (Rb_inv @ pts.T).T + tb_inv
        for pb, r in zip(pts_b, rads):
            if -0.46 <= pb[0] <= 0.45 and -0.17 <= pb[1] <= 0.17 and -0.11 <= pb[2] <= 0.080 + r * 0.5:
                return False
        return True

    def audit_pose(
        self,
        T_map_link0: np.ndarray,
        T_map_base: np.ndarray,
        q_arm: Sequence[float],
        check_fov: bool = True,
        standoff_m: Optional[float] = None,
        is_scan: bool = False,
        early_stop_mm: Optional[float] = None,
        dog_only: bool = False,
        use_esdf_skip: bool = False,
    ) -> Dict[str, Any]:
        """对单个关节角执行全量 17 部件精确碰撞 + 地面净空 + IL-PF170 FOV 审查。

        说明：
          - is_scan=True 时为精配准扫描态，紫铜喷嘴不做末端 40 mm 豁免（全长严格防碰）；
          - is_scan=False 时为焊接可达审查态，允许喷嘴末端 40 mm 近缝段贴近焊缝；
          - use_esdf_skip=True 仅用于海量候选初选加速，全部最终导出点必须 use_esdf_skip=False。
        """
        links = self.kin.fk_links(q_arm)
        T_map_6 = T_map_link0 @ links['Link_6']
        R6, p6 = T_map_6[:3, :3], T_map_6[:3, 3]
        asm = self.torch_g

        T_map_clutch = T_map_6 @ asm.T_6_clutch
        Rc_w, pc_w = T_map_clutch[:3, :3], T_map_clutch[:3, 3]
        T_map_noz = T_map_6 @ asm.T_6_noz
        Rn_w, pn_w = T_map_noz[:3, :3], T_map_noz[:3, 3]
        T_map_sbox = T_map_6 @ asm.T_6_sensor_box

        def f6(v: Sequence[float]) -> np.ndarray:
            return R6 @ np.asarray(v, dtype=np.float64) + p6

        # 喷嘴检测长度：
        #   - 扫描态：扣除胶囊端部半球半径 noz_r，使 FCL 包络外表面精确止于紫铜喷嘴物理端面；
        #   - 焊接态：豁免喷嘴最末端 tip_exempt 近缝贴焊段。
        noz_check_end = max(
            asm.exit_l + 0.010,
            (asm.noz_total - asm.stick_l - asm.noz_r) if is_scan else (asm.noz_total - asm.tip_exempt),
        )

        # 构造全部 17 部件原始几何列表：(name, p0, p1, radius, check_dog, is_box, box_T, box_sz)
        # 优先检查最易干涉的末端工具与传感器，加速 early_stop
        caps_spec = [
            ('torch_nozzle', pn_w, pn_w + Rn_w @ np.array([0.0, 0.0, noz_check_end]), asm.noz_r, True),
            ('neck_arc_2', pc_w + Rc_w @ asm.arc_mid_in_clutch, pc_w + Rc_w @ asm.arc_end_in_clutch, asm.neck_r, True),
            ('neck_arc_1', pc_w, pc_w + Rc_w @ asm.arc_mid_in_clutch, asm.neck_r, True),
            ('wire_cable', f6(asm.cable_p0), f6(asm.cable_p1), asm.cable_r, True),
            ('collision_sensor', f6((asm.off_x, 0.0, asm.clutch_front_z - asm.clutch_len)), pc_w, asm.clutch_r, True),
            ('ext_bracket_clamp', f6((asm.off_x, 0.0, 0.022)), f6((asm.off_x, 0.0, asm.brk_z + 0.015)), 0.026, True),
            ('flange_plate', p6, f6((0.0, 0.0, asm.flange_thick)), asm.flange_r, True),
        ]

        # 追加 Zu7 8 个 STL 实测连杆胶囊
        for cname, lname, p0_loc, p1_loc, rad, chk_dog in self.arm_capsules:
            Tl = T_map_link0 @ links[lname]
            Rl, tl = Tl[:3, :3], Tl[:3, 3]
            caps_spec.append((cname, Rl @ p0_loc + tl, Rl @ p1_loc + tl, rad, chk_dog))

        # 追加传感器支架胶囊
        if asm.sensor_enabled:
            p_b0 = pc_w + Rc_w @ asm.arc_mid_in_clutch
            p_b1 = T_map_sbox[:3, 3]
            caps_spec.append(('sensor_bracket', p_b0, p_b1, asm.bracket_r, True))

        # 1. 地面最小净空检查（所有部件）
        min_clr_mm = 1e9
        min_pair = ('none', 'none')
        for pname, p0, p1, rad, _ in caps_spec:
            g_clr_mm = (min(float(p0[2]), float(p1[2])) - rad) * 1000.0
            if g_clr_mm < min_clr_mm:
                min_clr_mm = g_clr_mm
                min_pair = (pname, 'ground')
            if g_clr_mm < self.min_ground_m * 1000.0:
                if early_stop_mm is not None:
                    return {'min_clearance_mm': round(g_clr_mm, 3), 'min_pair': (pname, 'ground'), 'collision': True, 'fov_visible': False, 'fov_blocked_rays': -1}

        if asm.sensor_enabled:
            bs = asm.sensor_box
            # 精确盒体在世界 Z 轴上的半投影高度（避免外接球过度保守导致低姿误判擦地）
            hz_box = 0.5 * float(np.sum(np.abs(T_map_sbox[2, :3]) * bs))
            g_sbox = (float(T_map_sbox[2, 3]) - hz_box) * 1000.0
            if g_sbox < min_clr_mm:
                min_clr_mm = g_sbox
                min_pair = ('sensor_box', 'ground')
            if g_sbox < self.min_ground_m * 1000.0 and early_stop_mm is not None:
                return {'min_clearance_mm': round(g_sbox, 3), 'min_pair': ('sensor_box', 'ground'), 'collision': True, 'fov_visible': False, 'fov_blocked_rays': -1}

        # 1b. 严禁机械臂/焊枪/传感器任意部件钻入工件或架空障碍物正下方空间
        if (not dog_only) and self.no_under_zones:
            for pname, p0, p1, rad, _ in caps_spec:
                pm = 0.5 * (p0 + p1)
                pad_xy = max(0.0, float(rad) - 0.005)
                for zname, z_obb, z_bot in self.no_under_zones:
                    z_lim = z_bot - 0.005
                    for pt_c in (p0, pm, p1):
                        if float(pt_c[2]) < z_lim and pt_in_box(float(pt_c[0]), float(pt_c[1]), z_obb, margin=pad_xy):
                            return {
                                'min_clearance_mm': -1.0,
                                'min_pair': (pname, f'under:{zname}'),
                                'collision': True,
                                'fov_visible': False,
                                'fov_blocked_rays': -1,
                            }
            if asm.sensor_enabled:
                sc = T_map_sbox[:3, 3]
                s_rad = 0.5 * float(min(asm.sensor_box))
                for zname, z_obb, z_bot in self.no_under_zones:
                    if float(sc[2]) < z_bot - 0.005 and pt_in_box(float(sc[0]), float(sc[1]), z_obb, margin=max(0.0, s_rad - 0.005)):
                        return {
                            'min_clearance_mm': -1.0,
                            'min_pair': ('sensor_box', f'under:{zname}'),
                            'collision': True,
                            'fov_visible': False,
                            'fov_blocked_rays': -1,
                        }

        # 2. 精确碰撞距离检测（C++ FCL 主路径 / trimesh-BVH 备路径）
        # 2a. 快速解析自碰撞早停预检（在分配 17 个 C++ FCL 对象前先拦截明显焊枪/相机自碰，提速约 2~3 倍）
        if early_stop_mm is not None:
            caps_fast: Dict[str, Tuple[np.ndarray, np.ndarray, float, np.ndarray, float]] = {}
            for pname, p0, p1, rad, _ in caps_spec:
                mid = 0.5 * (p0 + p1)
                br = 0.5 * float(np.linalg.norm(p1 - p0)) + float(rad)
                caps_fast[pname] = (p0, p1, float(rad), mid, br)
            Ts_inv_f = inv_T(T_map_sbox)
            sbox_half_f = 0.5 * asm.sensor_box
            sbox_br_f = float(np.linalg.norm(sbox_half_f))
            gate_m = float(early_stop_mm) * 1e-3 + 0.002
            for na, nb in self.self_pairs:
                if na == 'sensor_box' or nb == 'sensor_box':
                    other = nb if na == 'sensor_box' else na
                    if other not in caps_fast:
                        continue
                    p0, p1, rad, mid, br = caps_fast[other]
                    if float(np.linalg.norm(T_map_sbox[:3, 3] - mid)) - (sbox_br_f + br) > gate_m:
                        continue
                    p0_l = Ts_inv_f[:3, :3] @ p0 + Ts_inv_f[:3, 3]
                    p1_l = Ts_inv_f[:3, :3] @ p1 + Ts_inv_f[:3, 3]
                    d_mm = _capsule_to_box_approx_m(p0_l, p1_l, rad, np.zeros(3), sbox_half_f) * 1000.0
                else:
                    if na not in caps_fast or nb not in caps_fast:
                        continue
                    a0, a1, ra, ma, bra = caps_fast[na]
                    b0, b1, rb, mb, brb = caps_fast[nb]
                    if float(np.linalg.norm(ma - mb)) - (bra + brb) > gate_m:
                        continue
                    d_mm = (_segment_segment_dist_m(a0, a1, b0, b1) - (ra + rb)) * 1000.0
                if d_mm < early_stop_mm:
                    return {
                        'min_clearance_mm': round(float(d_mm), 3),
                        'min_pair': (na, nb),
                        'collision': True,
                        'fov_visible': False,
                        'fov_blocked_rays': -1,
                    }

        T_dog_box = T_map_base.copy()
        T_dog_box[:3, 3] = T_map_base[:3, :3] @ self.dog_box_center + T_map_base[:3, 3]

        if HAS_FCL:
            dog_obj = fcl.CollisionObject(
                fcl.Box(float(self.dog_box_sz[0]), float(self.dog_box_sz[1]), float(self.dog_box_sz[2])),
                fcl.Transform(T_dog_box[:3, :3], T_dog_box[:3, 3]),
            )
            parts: List[Tuple[str, Any, bool, np.ndarray, float]] = []
            parts_by_name: Dict[str, Tuple[Any, np.ndarray, float]] = {}
            for pname, p0, p1, rad, chk_dog in caps_spec:
                Rc, mid, L = capsule_transform(p0, p1)
                obj = fcl.CollisionObject(fcl.Capsule(float(rad), float(L)), fcl.Transform(Rc, mid))
                br = 0.5 * L + float(rad)
                parts.append((pname, obj, chk_dog, mid, br))
                parts_by_name[pname] = (obj, mid, br)
            if asm.sensor_enabled:
                bs = asm.sensor_box
                sobj = fcl.CollisionObject(
                    fcl.Box(float(bs[0]), float(bs[1]), float(bs[2])),
                    fcl.Transform(T_map_sbox[:3, :3], T_map_sbox[:3, 3]),
                )
                sbr = 0.5 * float(np.linalg.norm(bs))
                parts.append(('sensor_box', sobj, True, T_map_sbox[:3, 3], sbr))
                parts_by_name['sensor_box'] = (sobj, T_map_sbox[:3, 3], sbr)

            # 2a. 内部自碰撞精确 FCL 检查（焊枪/相机 ↔ 机械臂连杆，以及机械臂非相邻连杆；无条件开启）
            self_prune_m = (
                (early_stop_mm * 1e-3 + 0.002)
                if early_stop_mm is not None
                else None
            )
            for na, nb in self.self_pairs:
                ea = parts_by_name.get(na)
                eb = parts_by_name.get(nb)
                if ea is None or eb is None:
                    continue
                obja, ma, bra = ea
                objb, mb, brb = eb
                # 包围球快速下界剪枝（仅在确知间距大于门禁或当前最小间隙时跳过）
                lb_m = float(np.linalg.norm(ma - mb)) - (bra + brb)
                if self_prune_m is not None and lb_m > self_prune_m:
                    continue
                if self_prune_m is None and lb_m * 1000.0 >= min_clr_mm:
                    continue
                cres = fcl.CollisionResult()
                if fcl.collide(obja, objb, self.col_req, cres) > 0:
                    return {
                        'min_clearance_mm': -1.0,
                        'min_pair': (na, nb),
                        'collision': True,
                        'fov_visible': False,
                        'fov_blocked_rays': -1,
                    }
                dres = fcl.DistanceResult()
                d_mm = float(fcl.distance(obja, objb, self.dist_req, dres)) * 1000.0
                if d_mm < min_clr_mm:
                    min_clr_mm = d_mm
                    min_pair = (na, nb)
                if early_stop_mm is not None and d_mm < early_stop_mm:
                    return {
                        'min_clearance_mm': round(d_mm, 3),
                        'min_pair': (na, nb),
                        'collision': True,
                        'fov_visible': False,
                        'fov_blocked_rays': -1,
                    }

            esdf_lb = None
            if use_esdf_skip and (not dog_only) and self.esdf is not None:
                mids = np.array([p[3] for p in parts], dtype=np.float64)
                esdf_lb = self.esdf.query_points(mids)
            esdf_pad_m = (self.esdf.voxel * 1.8 if self.esdf is not None else 0.035) + max(
                self.min_clr_mm * 1e-3,
                0.0 if early_stop_mm is None else early_stop_mm * 1e-3,
            )

            for pi, (pname, pobj, chk_dog, _, bound_r) in enumerate(parts):
                targets = [('q25_body', dog_obj)] if dog_only else (
                    ([('q25_body', dog_obj)] if chk_dog else []) + self.env_fcl_objs
                )
                for oname, oobj in targets:
                    if esdf_lb is not None and oname == 'workpiece':
                        if esdf_lb[pi] - bound_r > esdf_pad_m:
                            continue
                    cres = fcl.CollisionResult()
                    if fcl.collide(pobj, oobj, self.col_req, cres) > 0:
                        return {
                            'min_clearance_mm': -1.0,
                            'min_pair': (pname, oname),
                            'collision': True,
                            'fov_visible': False,
                            'fov_blocked_rays': -1,
                        }
                    dres = fcl.DistanceResult()
                    d_mm = float(fcl.distance(pobj, oobj, self.dist_req, dres)) * 1000.0
                    if d_mm < min_clr_mm:
                        min_clr_mm = d_mm
                        min_pair = (pname, oname)
                    if early_stop_mm is not None and d_mm < early_stop_mm:
                        return {
                            'min_clearance_mm': round(d_mm, 3),
                            'min_pair': (pname, oname),
                            'collision': True,
                            'fov_visible': False,
                            'fov_blocked_rays': -1,
                        }
        else:
            # 裸 Windows 无 python-fcl 时的精确几何回退：先检内部自碰（解析胶囊-胶囊/OBB），再检外部障碍
            caps_map: Dict[str, Tuple[np.ndarray, np.ndarray, float, np.ndarray, float]] = {}
            for pname, p0, p1, rad, _ in caps_spec:
                mid = 0.5 * (p0 + p1)
                br = 0.5 * float(np.linalg.norm(p1 - p0)) + float(rad)
                caps_map[pname] = (p0, p1, float(rad), mid, br)
            Ts_inv = inv_T(T_map_sbox)
            sbox_half = 0.5 * asm.sensor_box
            sbox_br = float(np.linalg.norm(sbox_half))

            for na, nb in self.self_pairs:
                if na == 'sensor_box' or nb == 'sensor_box':
                    other = nb if na == 'sensor_box' else na
                    if other not in caps_map:
                        continue
                    p0, p1, rad, mid, br = caps_map[other]
                    if early_stop_mm is not None and float(np.linalg.norm(T_map_sbox[:3, 3] - mid)) - (sbox_br + br) > (early_stop_mm * 1e-3 + 0.002):
                        continue
                    p0_l = Ts_inv[:3, :3] @ p0 + Ts_inv[:3, 3]
                    p1_l = Ts_inv[:3, :3] @ p1 + Ts_inv[:3, 3]
                    d_mm = _capsule_to_box_approx_m(p0_l, p1_l, rad, np.zeros(3), sbox_half) * 1000.0
                else:
                    if na not in caps_map or nb not in caps_map:
                        continue
                    a0, a1, ra, ma, bra = caps_map[na]
                    b0, b1, rb, mb, brb = caps_map[nb]
                    if early_stop_mm is not None and float(np.linalg.norm(ma - mb)) - (bra + brb) > (early_stop_mm * 1e-3 + 0.002):
                        continue
                    d_mm = (_segment_segment_dist_m(a0, a1, b0, b1) - (ra + rb)) * 1000.0
                if d_mm < min_clr_mm:
                    min_clr_mm, min_pair = d_mm, (na, nb)
                if early_stop_mm is not None and d_mm < early_stop_mm:
                    return {'min_clearance_mm': round(d_mm, 3), 'min_pair': min_pair, 'collision': True, 'fov_visible': False, 'fov_blocked_rays': -1}

            T_dog_inv = inv_T(T_dog_box)
            dog_half = 0.5 * self.dog_box_sz
            all_check = list(caps_spec)
            if asm.sensor_enabled:
                sr = 0.5 * float(np.min(asm.sensor_box))
                all_check.append(('sensor_box', T_map_sbox[:3, 3], T_map_sbox[:3, 3], sr, True))

            sample_pts = []
            sample_meta = []
            for pname, p0, p1, rad, chk_dog in all_check:
                if chk_dog:
                    p0_d = T_dog_inv[:3, :3] @ p0 + T_dog_inv[:3, 3]
                    p1_d = T_dog_inv[:3, :3] @ p1 + T_dog_inv[:3, 3]
                    d_mm = _capsule_to_box_approx_m(p0_d, p1_d, rad, np.zeros(3), dog_half) * 1000.0
                    if d_mm < min_clr_mm:
                        min_clr_mm, min_pair = d_mm, (pname, 'q25_body')
                    if early_stop_mm is not None and d_mm < early_stop_mm:
                        return {'min_clearance_mm': round(d_mm, 3), 'min_pair': min_pair, 'collision': True, 'fov_visible': False, 'fov_blocked_rays': -1}
                if not dog_only:
                    for oname, oc, osz in self.static_boxes:
                        d_mm = _capsule_to_box_approx_m(p0, p1, rad, oc, 0.5 * osz) * 1000.0
                        if d_mm < min_clr_mm:
                            min_clr_mm, min_pair = d_mm, (pname, oname)
                        if early_stop_mm is not None and d_mm < early_stop_mm:
                            return {'min_clearance_mm': round(d_mm, 3), 'min_pair': min_pair, 'collision': True, 'fov_visible': False, 'fov_blocked_rays': -1}
                    for t in (0.0, 0.33, 0.67, 1.0):
                        sample_pts.append(p0 * (1.0 - t) + p1 * t)
                        sample_meta.append((pname, rad))
            if (not dog_only) and sample_pts:
                pts_arr = np.asarray(sample_pts, dtype=np.float64)
                if self._vtk_sdist is not None:
                    dists = [float(self._vtk_sdist.EvaluateFunction(p.tolist())) for p in pts_arr]
                else:
                    dists, _ = self._kdtree_pts.query(pts_arr)
                for (pname, rad), dist_m in zip(sample_meta, dists):
                    d_mm = (float(dist_m) - rad) * 1000.0
                    if d_mm < min_clr_mm:
                        min_clr_mm, min_pair = d_mm, (pname, 'workpiece_or_env')
                    if early_stop_mm is not None and d_mm < early_stop_mm:
                        return {'min_clearance_mm': round(d_mm, 3), 'min_pair': min_pair, 'collision': True, 'fov_visible': False, 'fov_blocked_rays': -1}

        # 3. IL-PF170 激光扇面遮挡检查
        fov_ok, blocked = True, 0
        if check_fov and asm.sensor_enabled and (not dog_only):
            T_map_sen = T_map_6 @ asm.T_6_sensor
            fov_ok, blocked = self.check_sensor_fov(T_map_sen, standoff_m=standoff_m)

        return {
            'min_clearance_mm': round(float(min_clr_mm), 3),
            'min_pair': min_pair,
            'collision': bool(min_clr_mm < self.min_clr_mm),
            'fov_visible': bool(fov_ok),
            'fov_blocked_rays': int(blocked),
        }
