"""
================================================================================
文件：core/nav2d.py
用途：2D 地面避障底盘站位校验、低姿悬挑衔接位、外撤防刮碰、8 邻域 A* 路径规划与
      逐帧 OBB 穿模检测（同时支持单工件、多工件与可选车间静态障碍物）。
================================================================================
"""
import heapq
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .q2b_posture import STANCE_MODES
from .transforms import unit


def pt_in_box(x: float, y: float, box: Sequence[float], margin: float = 0.0) -> bool:
    """判断 2D 点 (x, y) 是否落入膨胀 margin 后的 AABB (xmin, xmax, ymin, ymax)。"""
    return (box[0] - margin) <= x <= (box[1] + margin) and (box[2] - margin) <= y <= (box[3] + margin)


def pt_in_boxes(x: float, y: float, boxes: Sequence[Sequence[float]], margin: float = 0.0) -> bool:
    """判断 2D 点是否落入任意一个膨胀后的 AABB 内。"""
    return any(pt_in_box(x, y, b, margin) for b in boxes)


def obb_hits_aabb(cx: float, cy: float, yaw: float, hl: float, hw: float, box: Sequence[float]) -> bool:
    """分离轴定理（SAT）：检测中心 (cx, cy)、朝向 yaw、半长 hl、半宽 hw 的 OBB 与 AABB 是否相交。"""
    c, s = math.cos(yaw), math.sin(yaw)
    pts = [
        (cx + sx * hl * c - sy * hw * s, cy + sx * hl * s + sy * hw * c)
        for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)
    ]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if max(xs) < box[0] or min(xs) > box[1] or max(ys) < box[2] or min(ys) > box[3]:
        return False
    bpts = [(box[0], box[2]), (box[1], box[2]), (box[1], box[3]), (box[0], box[3])]
    for ax, ay in ((c, s), (-s, c)):
        dp = [p[0] * ax + p[1] * ay for p in pts]
        bp = [p[0] * ax + p[1] * ay for p in bpts]
        if max(dp) < min(bp) or min(dp) > max(bp):
            return False
    return True


def extract_env_boxes_2d(cfg: Dict[str, Any]) -> List[Tuple[float, float, float, float]]:
    """从配置中提取全部已启用的车间障碍（含参数化障碍盒与上传的 3D 环境 CAD 网格）的地面 2D AABB。"""
    boxes: List[Tuple[float, float, float, float]] = []
    derived = cfg.get('_env_derived')
    if derived is not None:
        for obs in derived:
            if not obs.get('enabled', True):
                continue
            ab = obs['aabb_2d']
            boxes.append((float(ab[0]), float(ab[1]), float(ab[2]), float(ab[3])))
        return boxes

    for obs in cfg['scene'].get('environment_obstacles_map', []) or []:
        if not obs.get('enabled', True):
            continue
        c = obs.get('center_xyz_m', obs.get('xyz_m', [0.0, 0.0, 0.5]))
        sz = obs.get('size_xyz_m', [0.4, 0.4, 1.0])
        boxes.append((
            float(c[0] - 0.5 * sz[0]), float(c[0] + 0.5 * sz[0]),
            float(c[1] - 0.5 * sz[1]), float(c[1] + 0.5 * sz[1]),
        ))
    return boxes


def dog_pose_valid(
    pose_xyyaw: Sequence[float],
    mode_name: str,
    wp_entries: Sequence[Dict[str, Any]],
    arm_mount_xyz: Sequence[float],
    deck_top_z_local: float = 0.0814,
    extra_pad: float = 0.02,
    arm_pad: float = 0.10,
    env_boxes: Optional[Sequence[Sequence[float]]] = None,
) -> bool:
    """校验机器狗在指定平面位姿与站姿下是否与全部工件、工装台及车间障碍无碰。"""
    sp = STANCE_MODES[mode_name]
    x, y, yaw = float(pose_xyyaw[0]), float(pose_xyyaw[1]), float(pose_xyyaw[2])
    hl = sp['ob_hl'] + extra_pad
    hw = sp['ob_hw'] + extra_pad
    deck_top_z = sp['z'] + deck_top_z_local
    arm_x_w = x + float(arm_mount_xyz[0]) * math.cos(yaw) - float(arm_mount_xyz[1]) * math.sin(yaw)
    arm_y_w = y + float(arm_mount_xyz[0]) * math.sin(yaw) + float(arm_mount_xyz[1]) * math.cos(yaw)

    if env_boxes:
        for eb in env_boxes:
            if obb_hits_aabb(x, y, yaw, hl, hw, eb):
                return False

    for we in wp_entries:
        if we.get('stand_box') is not None and obb_hits_aabb(x, y, yaw, hl, hw, we['stand_box']):
            return False
        if deck_top_z + 0.05 >= we['wp_z']:
            if obb_hits_aabb(x, y, yaw, hl, hw, we['wp_box']):
                return False
        else:
            # 低姿/跪伏允许机身探入内缩工装台悬挑下方，但机械臂底座中心仍须保持安全外退
            if pt_in_box(arm_x_w, arm_y_w, we['wp_box'], arm_pad):
                return False
    return True


def outward_dir(pose_xyyaw: Sequence[float], wp_boxes: Sequence[Sequence[float]]) -> np.ndarray:
    """计算位姿相对最近工件外框的单位外法向 2D 向量（用于安全外撤与进站）。"""
    x, y, yaw = float(pose_xyyaw[0]), float(pose_xyyaw[1]), float(pose_xyyaw[2])
    best_d = 1e9
    best_v = None
    for b in wp_boxes:
        cx = min(max(x, b[0]), b[1])
        cy = min(max(y, b[2]), b[3])
        dx, dy = x - cx, y - cy
        dist = math.hypot(dx, dy)
        if dist < best_d:
            best_d = dist
            if dist > 1e-4:
                best_v = np.array([dx / dist, dy / dist], dtype=np.float64)
            else:
                edges = [
                    (abs(x - b[0]), (-1.0, 0.0)),
                    (abs(b[1] - x), (1.0, 0.0)),
                    (abs(y - b[2]), (0.0, -1.0)),
                    (abs(b[3] - y), (0.0, 1.0)),
                ]
                _, n = min(edges, key=lambda e: e[0])
                best_v = np.array(n, dtype=np.float64)
    if best_v is None:
        best_v = np.array([-math.cos(yaw), -math.sin(yaw)], dtype=np.float64)
    return best_v


def staging_pose(pose_xyyaw: Sequence[float], out_v: Sequence[float], wp_boxes: Sequence[Sequence[float]]) -> np.ndarray:
    """若目标站位处于低姿悬挑探入区，沿外法向退至 stand 站立完全无碰的衔接位。"""
    p = np.asarray(pose_xyyaw, dtype=np.float64)
    hl = STANCE_MODES['stand']['ob_hl'] + 0.03
    hw = STANCE_MODES['stand']['ob_hw'] + 0.03
    if not any(obb_hits_aabb(p[0], p[1], p[2], hl, hw, b) for b in wp_boxes):
        return p.copy()
    d = unit(out_v)
    for step in np.linspace(0.02, 0.85, 84):
        cx, cy = p[0] + d[0] * step, p[1] + d[1] * step
        if not any(obb_hits_aabb(cx, cy, p[2], hl, hw, b) for b in wp_boxes):
            return np.array([cx, cy, p[2]], dtype=np.float64)
    return np.array([p[0] + d[0] * 0.55, p[1] + d[1] * 0.55, p[2]], dtype=np.float64)


def safe_pullout_xy(
    pose_xyyaw: Sequence[float],
    out_v: Sequence[float],
    wp_boxes: Sequence[Sequence[float]],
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
    boxes: Sequence[Sequence[float]],
    margin: float,
    steps: int = 32,
) -> bool:
    """离散检查 2D 线段 p0->p1 是否穿过任意膨胀后的 AABB。"""
    for k in range(steps + 1):
        t = k / float(steps)
        if pt_in_boxes(p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t, boxes, margin):
            return True
    return False


def astar_2d(
    start_xy: Sequence[float],
    goal_xy: Sequence[float],
    boxes: Sequence[Sequence[float]],
    dog_safe_r: float = 0.58,
    res: float = 0.10,
) -> List[np.ndarray]:
    """8 邻域 2D 栅格 A* 避障路径搜索 + 视线拉直剪枝（永不无解直连穿模）。"""
    p0 = np.asarray(start_xy, dtype=np.float64)
    p1 = np.asarray(goal_xy, dtype=np.float64)
    if float(np.linalg.norm(p1 - p0)) < 1e-4:
        return [p0.copy()]
    if not seg_hits_boxes(p0, p1, boxes, dog_safe_r):
        return [p0.copy(), p1.copy()]

    xs = [p0[0], p1[0]] + [v for b in boxes for v in (b[0], b[1])]
    ys = [p0[1], p1[1]] + [v for b in boxes for v in (b[2], b[3])]
    gx0, gx1 = min(xs) - 2.4, max(xs) + 2.4
    gy0, gy1 = min(ys) - 2.4, max(ys) + 2.4
    nx = int(math.ceil((gx1 - gx0) / res)) + 1
    ny = int(math.ceil((gy1 - gy0) / res)) + 1

    def to_ij(pt: Sequence[float]) -> Tuple[int, int]:
        return (int(round((pt[0] - gx0) / res)), int(round((pt[1] - gy0) / res)))

    def to_xy(ij: Tuple[int, int]) -> np.ndarray:
        return np.array([gx0 + ij[0] * res, gy0 + ij[1] * res], dtype=np.float64)

    s_ij, g_ij = to_ij(p0), to_ij(p1)
    occ = np.zeros((nx, ny), dtype=bool)
    inflate = max(0.0, float(dog_safe_r) - 0.02)
    for ix in range(nx):
        wx = gx0 + ix * res
        for iy in range(ny):
            if pt_in_boxes(wx, gy0 + iy * res, boxes, inflate):
                occ[ix, iy] = True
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

    # 贪心视线拉直简化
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
    obs_boxes: Sequence[Sequence[float]],
    dog_safe_r: float = 0.58,
    res: float = 0.10,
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
    env_boxes: Optional[Sequence[Sequence[float]]] = None,
) -> bool:
    """单帧机器狗 OBB 穿模检查（供离线全帧校验与 Qt 客户端播放安全自检）。"""
    sp = STANCE_MODES[mode_name]
    hl, hw = sp['ob_hl'], sp['ob_hw']
    deck_top_z = float(dog6[2]) + deck_top_z_local
    cx, cy, yaw = float(dog6[0]), float(dog6[1]), float(dog6[3])
    if env_boxes:
        for eb in env_boxes:
            if obb_hits_aabb(cx, cy, yaw, hl, hw, eb):
                return False
    for we in wp_entries:
        if we.get('stand_box') is not None and obb_hits_aabb(cx, cy, yaw, hl, hw, we['stand_box']):
            return False
        if deck_top_z + 0.03 >= we['wp_z']:
            if obb_hits_aabb(cx, cy, yaw, hl, hw, we['wp_box']):
                return False
    return True
