"""
================================================================================
文件：core/nav2d.py
用途：2D 地面避障底盘站位校验、有向包围盒（OBB）分离轴碰撞与间距计算、多工件/障碍
      重叠预警、低姿悬挑衔接位、外撤防刮碰、8 邻域 A* 路径规划与逐帧 OBB 穿模检测
      （全面支持工件/障碍任意 6-DoF 旋转，严格保持旋转不变性）。
================================================================================
"""
import heapq
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .q2b_posture import STANCE_MODES
from .transforms import unit, wp_pt_to_map, xyzrpy_to_T

# 2D 障碍形状兼容类型：
#   - 5 元组 OBB：(cx, cy, yaw_rad, half_len_x, half_wid_y)
#   - 4 元组传统 AABB：(xmin, xmax, ymin, ymax)
Shape2D = Sequence[float]
Obb2D = Tuple[float, float, float, float, float]


def _as_obb(shape: Shape2D) -> Obb2D:
    """将 5 元组 OBB (cx, cy, yaw, hl, hw) 或旧版 4 元组 AABB 统一转换为 5 元组 OBB。"""
    if len(shape) == 5:
        return (
            float(shape[0]),
            float(shape[1]),
            float(shape[2]),
            max(1e-6, float(shape[3])),
            max(1e-6, float(shape[4])),
        )
    if len(shape) == 4:
        xmin, xmax, ymin, ymax = float(shape[0]), float(shape[1]), float(shape[2]), float(shape[3])
        return (
            0.5 * (xmin + xmax),
            0.5 * (ymin + ymax),
            0.0,
            max(1e-6, 0.5 * (xmax - xmin)),
            max(1e-6, 0.5 * (ymax - ymin)),
        )
    raise ValueError(f'无效的 2D 包围盒维度（需 4 元 AABB 或 5 元 OBB）：len={len(shape)}')


def obb_corners_2d(shape: Shape2D, margin: float = 0.0) -> List[Tuple[float, float]]:
    """返回 2D OBB（可选外扩 margin）在 map 系下的 4 个逆时针顶点。"""
    cx, cy, yaw, hl, hw = _as_obb(shape)
    c, s = math.cos(yaw), math.sin(yaw)
    ex, ey = hl + float(margin), hw + float(margin)
    return [
        (cx - ex * c + ey * s, cy - ex * s - ey * c),
        (cx + ex * c + ey * s, cy + ex * s - ey * c),
        (cx + ex * c - ey * s, cy + ex * s + ey * c),
        (cx - ex * c - ey * s, cy - ex * s + ey * c),
    ]


def obb_aabb_bounds(shape: Shape2D, margin: float = 0.0) -> Tuple[float, float, float, float]:
    """返回 2D OBB 的最小世界系外包矩形 (xmin, xmax, ymin, ymax)，用于确定 A* 搜索栅格范围。"""
    cx, cy, yaw, hl, hw = _as_obb(shape)
    ac, as_ = abs(math.cos(yaw)), abs(math.sin(yaw))
    rx = hl * ac + hw * as_ + float(margin)
    ry = hl * as_ + hw * ac + float(margin)
    return (cx - rx, cx + rx, cy - ry, cy + ry)


def compute_oriented_obb_2d(
    bmin_local: Sequence[float],
    bmax_local: Sequence[float],
    T_map_local: np.ndarray,
    scale: float = 1.0,
) -> Tuple[Obb2D, Tuple[float, float]]:
    """计算局部 3D 包围盒经缩放与 6-DoF 变换后的精确 2D 有向包围盒 OBB 与 Z 高度区间。

    无论工件/障碍如何绕 Z 旋转（或叠加滚转/俯仰），OBB 始终紧贴工件真实平面主轴，
    彻底消除传统世界系 AABB 在旋转 45° 时四角膨胀 30~55 cm 的失真。
    """
    lo = np.asarray(bmin_local, dtype=np.float64) * float(scale)
    hi = np.asarray(bmax_local, dtype=np.float64) * float(scale)
    corners = np.array([
        [x, y, z]
        for x in (lo[0], hi[0])
        for y in (lo[1], hi[1])
        for z in (lo[2], hi[2])
    ], dtype=np.float64)
    corners_map = np.array([wp_pt_to_map(T_map_local, c) for c in corners], dtype=np.float64)
    zmin = float(corners_map[:, 2].min())
    zmax = float(corners_map[:, 2].max())

    # 取局部 +X 在 map XY 平面上的投影方向作为 OBB 朝向角（极端竖置时回退至局部 +Y）
    vx, vy = float(T_map_local[0, 0]), float(T_map_local[1, 0])
    if math.hypot(vx, vy) > 1e-6:
        yaw = math.atan2(vy, vx)
    else:
        ux, uy = float(T_map_local[0, 1]), float(T_map_local[1, 1])
        yaw = math.atan2(uy, ux) - 0.5 * math.pi
    yaw = float((yaw + math.pi) % (2.0 * math.pi) - math.pi)

    c, s = math.cos(yaw), math.sin(yaw)
    lx = corners_map[:, 0] * c + corners_map[:, 1] * s
    ly = -corners_map[:, 0] * s + corners_map[:, 1] * c
    lx0, lx1 = float(lx.min()), float(lx.max())
    ly0, ly1 = float(ly.min()), float(ly.max())

    lcx, lcy = 0.5 * (lx0 + lx1), 0.5 * (ly0 + ly1)
    hl = max(1e-4, 0.5 * (lx1 - lx0))
    hw = max(1e-4, 0.5 * (ly1 - ly0))
    cx = lcx * c - lcy * s
    cy = lcx * s + lcy * c
    return (float(cx), float(cy), float(yaw), float(hl), float(hw)), (zmin, zmax)


def pt_dist_to_obb(x: float, y: float, shape: Shape2D) -> float:
    """计算 2D 点 (x, y) 到有向矩形 OBB 的精确欧氏外部距离（在内部时返回 0.0）。"""
    cx, cy, yaw, hl, hw = _as_obb(shape)
    dx, dy = float(x) - cx, float(y) - cy
    c, s = math.cos(yaw), math.sin(yaw)
    lx = dx * c + dy * s
    ly = -dx * s + dy * c
    qx = max(abs(lx) - hl, 0.0)
    qy = max(abs(ly) - hw, 0.0)
    return math.hypot(qx, qy)


def pt_in_box(x: float, y: float, box: Shape2D, margin: float = 0.0) -> bool:
    """判断 2D 点 (x, y) 是否落入外扩半径 margin 的圆角 OBB（兼容 4 元 AABB 与 5 元 OBB）。

    采用精确欧氏距离（圆角外扩 = OBB ⊕ 圆盘 margin），保证任意旋转角度下避障包络严格旋转不变。
    """
    m = float(margin)
    if m >= 0.0:
        return pt_dist_to_obb(x, y, box) <= m + 1e-12
    cx, cy, yaw, hl, hw = _as_obb(box)
    dx, dy = float(x) - cx, float(y) - cy
    c, s = math.cos(yaw), math.sin(yaw)
    lx = dx * c + dy * s
    ly = -dx * s + dy * c
    return abs(lx) <= (hl + m) and abs(ly) <= (hw + m)


def pt_in_boxes(x: float, y: float, boxes: Sequence[Shape2D], margin: float = 0.0) -> bool:
    """判断 2D 点是否落入任意一个外扩后的 OBB/AABB 内。"""
    return any(pt_in_box(x, y, b, margin) for b in boxes)


def obb_hits_obb(obb1: Shape2D, obb2: Shape2D) -> bool:
    """解析 4 轴分离轴定理（SAT）：精确检测两个任意朝向 2D OBB（或 AABB）是否相交。"""
    cx1, cy1, yaw1, hl1, hw1 = _as_obb(obb1)
    cx2, cy2, yaw2, hl2, hw2 = _as_obb(obb2)
    dx, dy = cx2 - cx1, cy2 - cy1
    # 快速外接圆剔除
    r_sum = math.hypot(hl1, hw1) + math.hypot(hl2, hw2)
    if dx * dx + dy * dy > (r_sum + 1e-9) ** 2:
        return False

    c1, s1 = math.cos(yaw1), math.sin(yaw1)
    c2, s2 = math.cos(yaw2), math.sin(yaw2)
    for ax, ay in ((c1, s1), (-s1, c1), (c2, s2), (-s2, c2)):
        proj_d = abs(dx * ax + dy * ay)
        ext1 = hl1 * abs(ax * c1 + ay * s1) + hw1 * abs(-ax * s1 + ay * c1)
        ext2 = hl2 * abs(ax * c2 + ay * s2) + hw2 * abs(-ax * s2 + ay * c2)
        if proj_d > ext1 + ext2 + 1e-12:
            return False
    return True


def obb_hits_aabb(cx: float, cy: float, yaw: float, hl: float, hw: float, box: Shape2D) -> bool:
    """兼容接口：检测给定 (cx, cy, yaw, hl, hw) 机器狗 OBB 与目标 OBB/AABB 是否相交。"""
    return obb_hits_obb((cx, cy, yaw, hl, hw), box)


def obb_2d_gap_m(obb1: Shape2D, obb2: Shape2D) -> float:
    """计算两个 2D OBB 之间的精确最小欧氏间隙（m）；相交/重叠时返回 0.0。"""
    o1 = _as_obb(obb1)
    o2 = _as_obb(obb2)
    if obb_hits_obb(o1, o2):
        return 0.0
    best = 1e9
    for px, py in obb_corners_2d(o1):
        d = pt_dist_to_obb(px, py, o2)
        if d < best:
            best = d
    for px, py in obb_corners_2d(o2):
        d = pt_dist_to_obb(px, py, o1)
        if d < best:
            best = d
    return float(best)


def extract_env_obbs_2d(cfg: Dict[str, Any]) -> List[Obb2D]:
    """从配置中提取全部已启用车间障碍（障碍盒与 3D 环境 CAD 网格）的精确 2D OBB。"""
    obbs: List[Obb2D] = []
    derived = cfg.get('_env_derived')
    if derived is not None:
        for obs in derived:
            if not obs.get('enabled', True):
                continue
            if 'obb_2d' in obs and obs['obb_2d'] is not None:
                obbs.append(_as_obb(obs['obb_2d']))
            else:
                obbs.append(_as_obb(obs['aabb_2d']))
        return obbs

    for obs in cfg['scene'].get('environment_obstacles_map', []) or []:
        if not obs.get('enabled', True):
            continue
        c = obs.get('center_xyz_m', obs.get('xyz_m', [0.0, 0.0, 0.5]))
        sz = obs.get('size_xyz_m', [0.4, 0.4, 1.0])
        rpy_deg = obs.get('rpy_deg', [0.0, 0.0, 0.0])
        T_obs = xyzrpy_to_T([float(v) for v in c], [math.radians(float(v)) for v in rpy_deg])
        half = 0.5 * np.asarray(sz, dtype=np.float64)
        obb, _ = compute_oriented_obb_2d(-half, +half, T_obs, scale=1.0)
        obbs.append(obb)
    return obbs


def extract_env_boxes_2d(cfg: Dict[str, Any]) -> List[Tuple[float, float, float, float]]:
    """兼容接口：返回已启用环境障碍的世界系 2D AABB 列表（新代码优先用 extract_env_obbs_2d）。"""
    return [obb_aabb_bounds(o) for o in extract_env_obbs_2d(cfg)]


def _item_obb_and_z(item: Dict[str, Any], is_env: bool = False) -> Tuple[Obb2D, Tuple[float, float]]:
    """从服务端派生字典或客户端实时工作区条目中提取精确 2D OBB 与 Z 高度区间。"""
    if 'wp_obb' in item and 'z_bounds_map' in item:
        return _as_obb(item['wp_obb']), (float(item['z_bounds_map'][0]), float(item['z_bounds_map'][1]))
    if 'obb_2d' in item and 'z_bounds_map' in item:
        return _as_obb(item['obb_2d']), (float(item['z_bounds_map'][0]), float(item['z_bounds_map'][1]))

    rpy_deg = [float(v) for v in item.get('rpy_deg', [0.0, 0.0, 0.0])]
    rpy_rad = [math.radians(v) for v in rpy_deg]
    if is_env:
        kind = str(item.get('kind', 'box'))
        if kind == 'mesh':
            xyz = [float(v) for v in item.get('xyz_m', item.get('center_xyz_m', [0.0, 0.0, 0.0]))]
            scale = float(item.get('scale', 1.0))
            bmin = item.get('bbox_min_local_m', [-0.2, -0.2, 0.0])
            bmax = item.get('bbox_max_local_m', [0.2, 0.2, 0.8])
            return compute_oriented_obb_2d(bmin, bmax, xyzrpy_to_T(xyz, rpy_rad), scale=scale)
        xyz = [float(v) for v in item.get('center_xyz_m', item.get('xyz_m', [0.0, 0.0, 0.5]))]
        sz = [float(v) for v in item.get('size_xyz_m', [0.4, 0.4, 1.0])]
        half = [0.5 * v for v in sz]
        return compute_oriented_obb_2d([-half[0], -half[1], -half[2]], half, xyzrpy_to_T(xyz, rpy_rad), scale=1.0)

    xyz = [float(v) for v in item.get('xyz_m', [0.0, 0.0, 0.0])]
    T_map_wp = xyzrpy_to_T(xyz, rpy_rad)
    # 注意：bbox_min_wp_m / bbox_max_wp_m 在工作区状态中已经乘过原 scale；若传入未缩放 bbox_min_m 则乘 scale
    if 'bbox_min_wp_m' in item and 'bbox_max_wp_m' in item:
        bmin = item['bbox_min_wp_m']
        bmax = item['bbox_max_wp_m']
        scale_ratio = float(item.get('_preview_scale_ratio', 1.0))
        return compute_oriented_obb_2d(bmin, bmax, T_map_wp, scale=scale_ratio)
    bmin = item.get('bbox_min_m', [-0.5, -0.5, 0.0])
    bmax = item.get('bbox_max_m', [0.5, 0.5, 0.2])
    return compute_oriented_obb_2d(bmin, bmax, T_map_wp, scale=float(item.get('scale', 1.0)))


def detect_scene_layout_warnings(
    workpieces: Sequence[Dict[str, Any]],
    env_obstacles: Optional[Sequence[Dict[str, Any]]] = None,
    dog_min_gap_m: float = 0.55,
) -> List[Dict[str, Any]]:
    """实时检测场景中多工件之间、工件与环境障碍之间的 3D 重叠碰撞及过窄通道预警。

    前后端共用同一检测函数（FastAPI 工作区状态与 Qt 客户端 60 FPS 调位实时预警零偏差）。
    返回列表中每项含：severity ('error'|'warning'), kind ('collision'|'vertical_overlap'|'narrow_gap'),
    ids ([id_a, id_b]), gap_m (float), message (str)。
    """
    enabled_wps = [w for w in (workpieces or []) if w.get('enabled', True)]
    wp_geom = []
    for w in enabled_wps:
        wid = str(w.get('workpiece_id') or w.get('id') or '')
        lbl = str(w.get('label') or wid)
        obb, zb = _item_obb_and_z(w, is_env=False)
        wp_geom.append((wid, lbl, obb, zb))

    env_geom = []
    for o in (env_obstacles or []):
        if not o.get('enabled', True):
            continue
        oid = str(o.get('obstacle_id') or o.get('id') or '')
        lbl = str(o.get('name') or oid)
        obb, zb = _item_obb_and_z(o, is_env=True)
        env_geom.append((oid, lbl, obb, zb))

    warnings: List[Dict[str, Any]] = []

    # 1. 多工件两两检测
    for i in range(len(wp_geom)):
        id_a, la, obb_a, zb_a = wp_geom[i]
        for j in range(i + 1, len(wp_geom)):
            id_b, lb, obb_b, zb_b = wp_geom[j]
            gap_2d = obb_2d_gap_m(obb_a, obb_b)
            z_overlap = (zb_a[0] < zb_b[1] - 1e-4) and (zb_b[0] < zb_a[1] - 1e-4)
            if gap_2d <= 1e-6 and z_overlap:
                warnings.append({
                    'severity': 'error',
                    'kind': 'collision',
                    'ids': [id_a, id_b],
                    'gap_m': 0.0,
                    'message': f'严重警告：工件「{la}」({id_a}) 与「{lb}」({id_b}) 发生 3D 重叠碰撞！请调整位置或角度。',
                })
            elif gap_2d <= 1e-6:
                z_gap = max(0.0, max(zb_a[0] - zb_b[1], zb_b[0] - zb_a[1]))
                warnings.append({
                    'severity': 'warning',
                    'kind': 'vertical_overlap',
                    'ids': [id_a, id_b],
                    'gap_m': round(float(z_gap), 3),
                    'message': f'摆放提醒：工件「{la}」与「{lb}」在水平投影重叠（竖直间距 {z_gap:.2f} m），请确认工装无干涉。',
                })
            elif gap_2d < float(dog_min_gap_m):
                warnings.append({
                    'severity': 'warning',
                    'kind': 'narrow_gap',
                    'ids': [id_a, id_b],
                    'gap_m': round(float(gap_2d), 3),
                    'message': (
                        f'通道过窄：工件「{la}」与「{lb}」水平净距仅 {gap_2d:.2f} m'
                        f'（小于机器狗通行安全宽度 {dog_min_gap_m:.2f} m），两工件间可能无法停站或穿行。'
                    ),
                })

    # 2. 工件与环境障碍检测
    for id_a, la, obb_a, zb_a in wp_geom:
        for id_e, le, obb_e, zb_e in env_geom:
            gap_2d = obb_2d_gap_m(obb_a, obb_e)
            z_overlap = (zb_a[0] < zb_e[1] - 1e-4) and (zb_e[0] < zb_a[1] - 1e-4)
            if gap_2d <= 1e-6 and z_overlap:
                warnings.append({
                    'severity': 'error',
                    'kind': 'collision',
                    'ids': [id_a, id_e],
                    'gap_m': 0.0,
                    'message': f'严重警告：工件「{la}」({id_a}) 与环境障碍「{le}」({id_e}) 发生 3D 重叠碰撞！',
                })
            elif gap_2d < float(dog_min_gap_m) and zb_e[1] > 0.05:
                warnings.append({
                    'severity': 'warning',
                    'kind': 'narrow_gap',
                    'ids': [id_a, id_e],
                    'gap_m': round(float(gap_2d), 3),
                    'message': f'通道过窄：工件「{la}」与环境障碍「{le}」水平净距仅 {gap_2d:.2f} m。',
                })

    # 按严重程度优先排序（error 在前，其次间隙越小越前）
    warnings.sort(key=lambda w: (0 if w['severity'] == 'error' else 1, w['gap_m']))
    return warnings


def dog_pose_valid(
    pose_xyyaw: Sequence[float],
    mode_name: str,
    wp_entries: Sequence[Dict[str, Any]],
    arm_mount_xyz: Sequence[float],
    deck_top_z_local: float = 0.0814,
    extra_pad: float = 0.02,
    arm_pad: float = 0.10,
    env_boxes: Optional[Sequence[Shape2D]] = None,
) -> bool:
    """校验机器狗在指定平面位姿与站姿下是否与全部工件、工装台及车间障碍精确 OBB 无碰。"""
    sp = STANCE_MODES[mode_name]
    x, y, yaw = float(pose_xyyaw[0]), float(pose_xyyaw[1]), float(pose_xyyaw[2])
    hl = sp['ob_hl'] + extra_pad
    hw = sp['ob_hw'] + extra_pad
    dog_obb = (x, y, yaw, hl, hw)
    deck_top_z = sp['z'] + deck_top_z_local
    arm_x_w = x + float(arm_mount_xyz[0]) * math.cos(yaw) - float(arm_mount_xyz[1]) * math.sin(yaw)
    arm_y_w = y + float(arm_mount_xyz[0]) * math.sin(yaw) + float(arm_mount_xyz[1]) * math.cos(yaw)

    if env_boxes:
        for eb in env_boxes:
            if obb_hits_obb(dog_obb, eb):
                return False

    for we in wp_entries:
        stand_shape = we.get('stand_obb') if we.get('stand_obb') is not None else we.get('stand_box')
        if stand_shape is not None and obb_hits_obb(dog_obb, stand_shape):
            return False
        wp_shape = we.get('wp_obb') if we.get('wp_obb') is not None else we['wp_box']
        if deck_top_z + 0.05 >= we['wp_z']:
            if obb_hits_obb(dog_obb, wp_shape):
                return False
        else:
            # 低姿/跪伏允许机身探入工件悬挑下方，但机械臂底座中心仍须保持精确 OBB 安全外退
            if pt_in_box(arm_x_w, arm_y_w, wp_shape, arm_pad):
                return False
    return True


def outward_dir(pose_xyyaw: Sequence[float], wp_boxes: Sequence[Shape2D]) -> np.ndarray:
    """计算位姿相对最近工件旋转 OBB 的单位外法向 2D 向量（用于安全外撤与进站）。"""
    x, y, yaw = float(pose_xyyaw[0]), float(pose_xyyaw[1]), float(pose_xyyaw[2])
    best_d = 1e9
    best_v = None
    for b in wp_boxes:
        cx, cy, byaw, hl, hw = _as_obb(b)
        c, s = math.cos(byaw), math.sin(byaw)
        dx, dy = x - cx, y - cy
        lx = dx * c + dy * s
        ly = -dx * s + dy * c
        clx = min(max(lx, -hl), hl)
        cly = min(max(ly, -hw), hw)
        dlx, dly = lx - clx, ly - cly
        dist = math.hypot(dlx, dly)
        if dist < best_d:
            best_d = dist
            if dist > 1e-4:
                nlx, nly = dlx / dist, dly / dist
            else:
                edges = [
                    (abs(lx + hl), (-1.0, 0.0)),
                    (abs(hl - lx), (1.0, 0.0)),
                    (abs(ly + hw), (0.0, -1.0)),
                    (abs(hw - ly), (0.0, 1.0)),
                ]
                _, (nlx, nly) = min(edges, key=lambda e: e[0])
            # 将 OBB 局部外法向旋转回 map 系
            best_v = np.array([nlx * c - nly * s, nlx * s + nly * c], dtype=np.float64)
    if best_v is None:
        best_v = np.array([-math.cos(yaw), -math.sin(yaw)], dtype=np.float64)
    return best_v


def staging_pose(pose_xyyaw: Sequence[float], out_v: Sequence[float], wp_boxes: Sequence[Shape2D]) -> np.ndarray:
    """若目标站位处于低姿悬挑探入区，沿精确外法向退至 stand 站立完全无碰的衔接位。"""
    p = np.asarray(pose_xyyaw, dtype=np.float64)
    hl = STANCE_MODES['stand']['ob_hl'] + 0.03
    hw = STANCE_MODES['stand']['ob_hw'] + 0.03
    if not any(obb_hits_obb((p[0], p[1], p[2], hl, hw), b) for b in wp_boxes):
        return p.copy()
    d = unit(out_v)
    for step in np.linspace(0.02, 0.85, 84):
        cx, cy = p[0] + d[0] * step, p[1] + d[1] * step
        if not any(obb_hits_obb((cx, cy, p[2], hl, hw), b) for b in wp_boxes):
            return np.array([cx, cy, p[2]], dtype=np.float64)
    return np.array([p[0] + d[0] * 0.55, p[1] + d[1] * 0.55, p[2]], dtype=np.float64)


def safe_pullout_xy(
    pose_xyyaw: Sequence[float],
    out_v: Sequence[float],
    wp_boxes: Sequence[Shape2D],
    dog_safe_r: float = 0.58,
) -> np.ndarray:
    """沿外法向直线退至 dog_safe_r 以外的安全旋转点，避免贴边原地转向刮碰工件。"""
    p = np.asarray(pose_xyyaw[:2], dtype=np.float64)
    d = unit(out_v)
    margin = float(dog_safe_r) + 0.05
    if not pt_in_boxes(p[0], p[1], wp_boxes, margin):
        return p.copy()
    for step in np.linspace(0.04, 1.60, 79):
        cand = p + d * step
        if not pt_in_boxes(cand[0], cand[1], wp_boxes, margin):
            return cand
    return p + d * 0.95


def seg_hits_boxes(
    p0: Sequence[float],
    p1: Sequence[float],
    boxes: Sequence[Shape2D],
    margin: float,
    steps: int = 32,
) -> bool:
    """离散检查 2D 线段 p0->p1 是否穿过任意外扩后的 OBB/AABB。"""
    dist = math.hypot(float(p1[0]) - float(p0[0]), float(p1[1]) - float(p0[1]))
    n_steps = max(int(steps), int(math.ceil(dist / 0.04)))
    for k in range(n_steps + 1):
        t = k / float(n_steps)
        if pt_in_boxes(p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t, boxes, margin):
            return True
    return False


def astar_2d(
    start_xy: Sequence[float],
    goal_xy: Sequence[float],
    boxes: Sequence[Shape2D],
    dog_safe_r: float = 0.58,
    res: float = 0.08,
) -> List[np.ndarray]:
    """8 邻域 2D 栅格 A* 避障路径搜索 + 视线拉直剪枝（支持旋转 OBB，永不无解直连穿模）。"""
    p0 = np.asarray(start_xy, dtype=np.float64)
    p1 = np.asarray(goal_xy, dtype=np.float64)
    if float(np.linalg.norm(p1 - p0)) < 1e-4:
        return [p0.copy()]
    if not seg_hits_boxes(p0, p1, boxes, dog_safe_r):
        return [p0.copy(), p1.copy()]

    xs = [float(p0[0]), float(p1[0])]
    ys = [float(p0[1]), float(p1[1])]
    for b in boxes:
        bx0, bx1, by0, by1 = obb_aabb_bounds(b, margin=float(dog_safe_r))
        xs.extend([bx0, bx1])
        ys.extend([by0, by1])
    gx0, gx1 = min(xs) - 2.2, max(xs) + 2.2
    gy0, gy1 = min(ys) - 2.2, max(ys) + 2.2
    nx = int(math.ceil((gx1 - gx0) / res)) + 1
    ny = int(math.ceil((gy1 - gy0) / res)) + 1

    def to_ij(pt: Sequence[float]) -> Tuple[int, int]:
        return (int(round((pt[0] - gx0) / res)), int(round((pt[1] - gy0) / res)))

    def to_xy(ij: Tuple[int, int]) -> np.ndarray:
        return np.array([gx0 + ij[0] * res, gy0 + ij[1] * res], dtype=np.float64)

    s_ij, g_ij = to_ij(p0), to_ij(p1)
    # 向量化构建精确 OBB 占据栅格（比双重 Python 循环提速 ~15 倍，分辨率 0.08m 毫秒级完成）
    wx_grid = gx0 + np.arange(nx, dtype=np.float64)[:, None] * res
    wy_grid = gy0 + np.arange(ny, dtype=np.float64)[None, :] * res
    occ = np.zeros((nx, ny), dtype=bool)
    inflate = max(0.0, float(dog_safe_r) - 0.02)
    inflate_sq = inflate * inflate
    for b in boxes:
        cx, cy, yaw, hl, hw = _as_obb(b)
        c, s = math.cos(yaw), math.sin(yaw)
        dx = wx_grid - cx
        dy = wy_grid - cy
        lx = dx * c + dy * s
        ly = -dx * s + dy * c
        qx = np.maximum(np.abs(lx) - hl, 0.0)
        qy = np.maximum(np.abs(ly) - hw, 0.0)
        occ |= (qx * qx + qy * qy) <= inflate_sq
    occ[s_ij] = False
    occ[g_ij] = False

    nbrs = (
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, 1.41421356), (-1, 1, 1.41421356), (1, -1, 1.41421356), (1, 1, 1.41421356),
    )
    gscore = {s_ij: 0.0}
    prev: Dict[Tuple[int, int], Tuple[int, int]] = {}
    pq = [(math.hypot(g_ij[0] - s_ij[0], g_ij[1] - s_ij[1]), s_ij)]
    found = False
    while pq:
        _, u = heapq.heappop(pq)
        if u == g_ij:
            found = True
            break
        gu = gscore[u]
        for dx, dy, w in nbrs:
            vx, vy = u[0] + dx, u[1] + dy
            if not (0 <= vx < nx and 0 <= vy < ny) or occ[vx, vy]:
                continue
            v = (vx, vy)
            ng = gu + w
            if ng < gscore.get(v, 1e18):
                gscore[v] = ng
                prev[v] = u
                heapq.heappush(pq, (ng + math.hypot(g_ij[0] - vx, g_ij[1] - vy), v))
    if not found:
        raise RuntimeError(f'2D A* 未找到避障路径: {p0.tolist()} -> {p1.tolist()}')

    raw = [p1.copy()]
    cur = g_ij
    while cur in prev:
        cur = prev[cur]
        raw.append(to_xy(cur))
    raw[-1] = p0.copy()
    raw.reverse()

    # 贪心视线拉直简化（基于精确旋转 OBB 外扩包络，路线自然紧贴旋转后的工件边线）
    simp = [raw[0]]
    i = 0
    while i < len(raw) - 1:
        j = len(raw) - 1
        while j > i + 1 and seg_hits_boxes(raw[i], raw[j], boxes, dog_safe_r):
            j -= 1
        simp.append(raw[j])
        i = j
    return simp


def plan_transit_path_map(
    cur_pose: Sequence[float],
    cur_out: Optional[Sequence[float]],
    dst_pose: Sequence[float],
    dst_out: Optional[Sequence[float]],
    obs_boxes: Sequence[Shape2D],
    dog_safe_r: float = 0.58,
    res: float = 0.08,
) -> Tuple[List[np.ndarray], float]:
    """生成从 cur_pose 到 dst_pose 的完整 2D 无碰路径点列表（map 系）与总路程 (m)。"""
    p0 = np.asarray(cur_pose[:2], dtype=np.float64)
    p1 = np.asarray(dst_pose[:2], dtype=np.float64)
    s0 = safe_pullout_xy(cur_pose, cur_out, obs_boxes, dog_safe_r) if cur_out is not None else p0
    s1 = safe_pullout_xy(dst_pose, dst_out, obs_boxes, dog_safe_r) if dst_out is not None else p1

    pts = [p0.copy()]
    if float(np.linalg.norm(s0 - p0)) > 1e-3:
        pts.append(s0.copy())
    mid = astar_2d(pts[-1], s1, obs_boxes, dog_safe_r=dog_safe_r, res=res)
    for mp_pt in mid[1:]:
        if float(np.linalg.norm(mp_pt - pts[-1])) > 1e-3:
            pts.append(mp_pt.copy())
    if float(np.linalg.norm(p1 - pts[-1])) > 1e-3:
        pts.append(p1.copy())

    dist = sum(float(np.linalg.norm(pts[k + 1] - pts[k])) for k in range(len(pts) - 1))
    return pts, dist


def check_frame_obb_safe(
    dog6: Sequence[float],
    mode_name: str,
    wp_entries: Sequence[Dict[str, Any]],
    deck_top_z_local: float = 0.0814,
    env_boxes: Optional[Sequence[Shape2D]] = None,
) -> bool:
    """单帧机器狗精确 OBB 穿模检查（供离线全帧校验与 Qt 客户端播放安全自检）。"""
    sp = STANCE_MODES[mode_name]
    hl, hw = sp['ob_hl'], sp['ob_hw']
    deck_top_z = float(dog6[2]) + deck_top_z_local
    dog_obb = (float(dog6[0]), float(dog6[1]), float(dog6[3]), hl, hw)
    if env_boxes:
        for eb in env_boxes:
            if obb_hits_obb(dog_obb, eb):
                return False
    for we in wp_entries:
        stand_shape = we.get('stand_obb') if we.get('stand_obb') is not None else we.get('stand_box')
        if stand_shape is not None and obb_hits_obb(dog_obb, stand_shape):
            return False
        wp_shape = we.get('wp_obb') if we.get('wp_obb') is not None else we['wp_box']
        if deck_top_z + 0.03 >= we['wp_z']:
            if obb_hits_obb(dog_obb, wp_shape):
                return False
    return True
