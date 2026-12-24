"""
================================================================================
文件：core/capture_planner.py
用途：阶段二核心规划器——在每个机器狗焊接站位，自动在相机可视范围内选取 n 个
      「工件表面覆盖率高、几何特征显著（棱边/筋板/拐角/焊缝周边）」的点云采集
      配准点位，并规划连接收臂位与全部采集点的无外部碰撞、无自身干涉机械臂过渡轨迹。

核心算法流程：
  1. extract_workpiece_surface_features：
     - 在 map 系工件三角网格上均匀采样（默认 1000 点），利用 cKDTree k=16 邻域
       计算法向离散度（1 - ||mean(N)||）与 PCA 表面曲率变化率，融合输出逐点
       几何特征显著度 salience ∈ [0, 1]；
  2. 站位局部配准 ROI 提取：
     - 以本站负责焊缝的包围盒为中心、扩展 local_roi_radius_m，筛选可从上方/侧向
       观测的工件表面点集 S_local，并对焊缝周边邻域给予显著度加权；
  3. 多视角候选相机位姿生成与硬门禁过滤：
     - 围绕高显著度锚点与焊缝起止点，在相机有效测距 [capture_range_min_m,
       capture_range_max_m] 与多方位/俯仰/滚转角下生成候选 T_map_sensor；
     - 逐候选严格通过：Zu7 解析 IK（J6 归并至 [-270°, +90°] 无线缆自碰墙区间）、
       关节软限位、雅可比奇异值 σ_min、84.6 kg 整机 3D 重心稳定、100% 精确 17 部件
       FCL（含外碰 + 内部自碰，is_scan=True 全长喷嘴防碰）与中心视线无遮挡校验；
  4. 精确视锥体 + VTK 遮挡射线覆盖评估：
     - 依据相机水平/垂直视场角（fov_h × fov_v）、有效测距区间与入射角（<= 75°）
       裁剪视锥内采样点，再用 VTK vtkCellLocator 逐点发射遮挡检测射线，得到精确
       无遮挡可见表面掩码 vis_mask；
  5. 子模贪心择优 n 个视点（n 为用户输入参数）：
     - 逐轮最大化「新增覆盖率 + feature_weight × 新增特征显著度 + 多视角视差奖励」，
       保证最终 n 个采集点位兼顾高表面覆盖与高配准几何特征；
  6. 无碰撞/无自碰关节过渡轨迹规划：
     - 从收臂姿态 home_q 经最近邻排序依次串联全部 n 个采集点位，逐段校验全量外碰
       与内部自碰（必要时自动启用抬升中间点或 6-DoF RRT-Connect 绕障）。
================================================================================
"""
import itertools
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree
import trimesh

from .collision import ComponentCollisionAuditor
from .kinematics_zu7 import Zu7Kinematics
from .q2b_posture import WholeBodyCoM
from .station_transit_planner import find_outer_side_j1_rad, unwrap_joint_vec_to_ref
from .torch_sensor import BentTorchSensorModel
from .transforms import T_to_pose6d_dict, inv_T, map_pt_to_wp, rodrigues, unit

try:
    from vtkmodules.vtkCommonCore import reference  # type: ignore
    _HAS_VTK_REF = True
except Exception:
    reference = None
    _HAS_VTK_REF = False


def extract_workpiece_surface_features(
    mesh_map: trimesh.Trimesh,
    n_samples: int = 1000,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """在工件 map 系网格表面均匀采样，计算每个采样点的外法向与几何特征显著度。

    几何特征显著度融合两项旋转/尺度不变的局部指标：
      - 法向离散度：1 - ||mean(N_neighbors)||（对棱边、筋板、折角极敏感）；
      - PCA 最小特征值占比：3 * λ_min / (λ_1 + λ_2 + λ_3)（对三维拐角、槽口敏感）。
    """
    cnt = max(64, int(n_samples))
    pts, face_idx = trimesh.sample.sample_surface(mesh_map, cnt, seed=seed)
    pts = np.asarray(pts, dtype=np.float64)
    norms = np.asarray(mesh_map.face_normals[face_idx], dtype=np.float64)
    # 单位化法向
    n_len = np.linalg.norm(norms, axis=1, keepdims=True)
    norms = np.where(n_len > 1e-9, norms / np.maximum(n_len, 1e-9), np.array([0.0, 0.0, 1.0]))

    k = min(16, len(pts))
    tree = cKDTree(pts)
    _, nn_idx = tree.query(pts, k=k)
    if k == 1:
        nn_idx = nn_idx[:, None]

    # 1. 法向离散度（平直大面接近 0，90° 筋板/折边接近 0.3~0.7）
    nbr_norms = norms[nn_idx]  # (N, k, 3)
    mean_n = np.mean(nbr_norms, axis=1)
    norm_var = 1.0 - np.clip(np.linalg.norm(mean_n, axis=1), 0.0, 1.0)

    # 2. 局部点云 PCA 曲率/非平面度
    nbr_pts = pts[nn_idx]  # (N, k, 3)
    centered = nbr_pts - np.mean(nbr_pts, axis=1, keepdims=True)
    cov = np.einsum('nki,nkj->nij', centered, centered) / max(1, k)
    eigvals = np.linalg.eigvalsh(cov)  # 升序 (N, 3)
    eigvals = np.maximum(eigvals, 0.0)
    eig_sum = np.sum(eigvals, axis=1) + 1e-12
    surf_var = 3.0 * eigvals[:, 0] / eig_sum

    raw = 0.65 * norm_var + 0.35 * surf_var
    scale_ref = float(np.percentile(raw, 95)) if len(raw) > 5 else float(np.max(raw))
    if scale_ref < 1e-6:
        salience = np.full(len(pts), 0.5, dtype=np.float64)
    else:
        salience = np.clip(raw / scale_ref, 0.05, 1.0)

    return {
        'pts': pts,
        'norms': norms,
        'salience': salience,
    }


def _unwrap_j6_wall_free(q: np.ndarray, kin: Zu7Kinematics) -> np.ndarray:
    """将单帧 J6 归并到与 home_q[5]=0° 连通的无线缆自碰墙区间 [-270°, +90°]。"""
    out = np.asarray(q, dtype=np.float64).copy()
    if out[5] > math.radians(90.0) and (out[5] - 2.0 * math.pi) >= kin.q_lo[5]:
        out[5] -= 2.0 * math.pi
    elif out[5] < math.radians(-270.0) and (out[5] + 2.0 * math.pi) <= kin.q_hi[5]:
        out[5] += 2.0 * math.pi
    return out


def _align_q_continuous(
    q_prev: np.ndarray,
    q_next: np.ndarray,
    kin: Zu7Kinematics,
    prefer_outer_j1_rad: Optional[float] = None,
) -> np.ndarray:
    """将目标关节角就近对齐到前驱角，禁止 J6 跨过 +90° 线缆禁区墙并在 180° 平手时优先外侧旋转。"""
    return unwrap_joint_vec_to_ref(q_prev, q_next, kin, prefer_outer_j1_rad=prefer_outer_j1_rad)


def _ray_unobstructed(
    o_sen: np.ndarray,
    p_target: np.ndarray,
    aud: ComponentCollisionAuditor,
    start_eps: float = 0.012,
    end_eps: float = 0.018,
) -> bool:
    """检查相机光心 o_sen 到目标表面点 p_target 之间是否存在工件/工装/障碍遮挡。"""
    vec = p_target - o_sen
    dist = float(np.linalg.norm(vec))
    if dist <= start_eps + end_eps + 0.005:
        return True
    u = vec / dist
    p0 = o_sen + start_eps * u
    p1 = o_sen + (dist - end_eps) * u

    if aud.vtk_loc is not None and _HAS_VTK_REF:
        t_ref, sub_ref = reference(0.0), reference(0)
        xh, pc = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
        hit = aud.vtk_loc.IntersectWithLine(p0, p1, 1e-6, t_ref, xh, pc, sub_ref)
        return hit == 0

    if aud.ray_mesh is not None:
        seg_len = dist - start_eps - end_eps
        locs, _, _ = aud.ray_mesh.ray.intersects_location(
            ray_origins=p0.reshape(1, 3),
            ray_directions=u.reshape(1, 3),
            multiple_hits=True,
        )
        for loc in locs:
            if float(np.linalg.norm(loc - p0)) <= seg_len:
                return False
        return True

    return True


def _eval_viewpoint_visibility(
    T_map_sensor: np.ndarray,
    roi_pts: np.ndarray,
    roi_norms: np.ndarray,
    torch_g: BentTorchSensorModel,
    aud: ComponentCollisionAuditor,
    max_incidence_cos: float = 0.25,
) -> np.ndarray:
    """精确评估给定相机位姿下，局部 ROI 中哪些表面采样点处于视锥/景深内且无遮挡。"""
    n_roi = len(roi_pts)
    vis = np.zeros(n_roi, dtype=bool)
    if n_roi == 0:
        return vis

    o_sen = T_map_sensor[:3, 3]
    R_sen = T_map_sensor[:3, :3]

    # 1. 向量化视锥 + 有效测距过滤
    rel = roi_pts - o_sen[None, :]
    p_cam = rel @ R_sen  # (N, 3): x, y, z in sensor frame (+Z 为光轴)
    z = p_cam[:, 2]
    tan_h = math.tan(0.5 * torch_g.capture_fov_h_rad)
    tan_v = math.tan(0.5 * torch_g.capture_fov_v_rad)

    in_frustum = (
        (z >= torch_g.capture_range_min_m)
        & (z <= torch_g.capture_range_max_m)
        & (np.abs(p_cam[:, 0]) <= z * tan_h)
        & (np.abs(p_cam[:, 1]) <= z * tan_v)
    )
    cand_idxs = np.nonzero(in_frustum)[0]
    if len(cand_idxs) == 0:
        return vis

    # 2. 表面入射角过滤（视线必须从表面外侧射入且与法向夹角 <= ~75°）
    to_cam = -rel[cand_idxs]
    d_norm = np.linalg.norm(to_cam, axis=1, keepdims=True)
    u_to_cam = to_cam / np.maximum(d_norm, 1e-9)
    cos_inc = np.sum(roi_norms[cand_idxs] * u_to_cam, axis=1)
    cand_idxs = cand_idxs[cos_inc >= max_incidence_cos]
    if len(cand_idxs) == 0:
        return vis

    # 3. 逐点 3D 网格遮挡射线检测（VTK C++ locator 极速查询）
    if aud.vtk_loc is not None and _HAS_VTK_REF:
        t_ref, sub_ref = reference(0.0), reference(0)
        xh, pc = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
        for idx in cand_idxs:
            pt = roi_pts[idx]
            vec = pt - o_sen
            dist = float(np.linalg.norm(vec))
            if dist <= 0.032:
                vis[idx] = True
                continue
            u = vec / dist
            p0 = o_sen + 0.012 * u
            p1 = o_sen + (dist - 0.018) * u
            if aud.vtk_loc.IntersectWithLine(p0, p1, 1e-6, t_ref, xh, pc, sub_ref) == 0:
                vis[idx] = True
    elif aud.ray_mesh is not None:
        origins = []
        dirs = []
        lens = []
        valid_ids = []
        for idx in cand_idxs:
            pt = roi_pts[idx]
            vec = pt - o_sen
            dist = float(np.linalg.norm(vec))
            if dist <= 0.032:
                vis[idx] = True
                continue
            u = vec / dist
            origins.append(o_sen + 0.012 * u)
            dirs.append(u)
            lens.append(dist - 0.030)
            valid_ids.append(int(idx))
        if valid_ids:
            locs, idx_ray, _ = aud.ray_mesh.ray.intersects_location(
                ray_origins=np.asarray(origins, dtype=np.float64),
                ray_directions=np.asarray(dirs, dtype=np.float64),
                multiple_hits=True,
            )
            blocked = set()
            for loc, ri in zip(locs, idx_ray):
                ri_i = int(ri)
                if float(np.linalg.norm(loc - origins[ri_i])) <= lens[ri_i]:
                    blocked.add(ri_i)
            for ri_i, pt_idx in enumerate(valid_ids):
                if ri_i not in blocked:
                    vis[pt_idx] = True
    else:
        vis[cand_idxs] = True

    return vis


def _build_camera_frame(o_cam: np.ndarray, z_axis: np.ndarray, roll_rad: float) -> np.ndarray:
    """由相机光心 o_cam、光轴 +Z 单位向量与绕光轴滚转角构造 4x4 相机位姿矩阵。"""
    z = unit(z_axis)
    up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(z, up_ref))) > 0.92:
        up_ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x0 = unit(np.cross(up_ref, z))
    x = unit(rodrigues(x0, z, roll_rad))
    y = np.cross(z, x)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, o_cam
    return T


def _segment_is_safe(
    q_a: np.ndarray,
    q_b: np.ndarray,
    T_link0: np.ndarray,
    T_base: np.ndarray,
    pose_map: Sequence[float],
    poly_half: Tuple[float, float],
    dog_m: float,
    dog_mp: np.ndarray,
    kin: Zu7Kinematics,
    com_eval: WholeBodyCoM,
    aud: ComponentCollisionAuditor,
    min_clr_mm: float,
    step_rad: float = 0.14,
) -> Tuple[bool, float, float]:
    """逐小步检查关节直线段 q_a -> q_b 的全量外碰 + 内部自碰 + 软限位 + 质心稳定。"""
    max_d = float(np.max(np.abs(q_b - q_a)))
    n_steps = max(2, int(math.ceil(max_d / step_rad)))
    min_clr = 1e9
    min_tip = 90.0
    for k in range(1, n_steps + 1):
        t = k / float(n_steps)
        q = (1.0 - t) * q_a + t * q_b
        if not kin.within_soft_limits(q):
            return False, -1.0, 0.0
        links = kin.fk_links(q)
        com_r = com_eval.evaluate(
            com_eval.compute_com(dog_m, dog_mp, T_link0, links),
            pose_map, poly_half, phase='work',
        )
        if not com_r['ok']:
            return False, -1.0, float(com_r['tip_angle_deg'])
        rep = aud.audit_pose(
            T_link0, T_base, q,
            check_fov=False, is_scan=True,
            early_stop_mm=min_clr_mm, use_esdf_skip=False,
        )
        if rep['collision'] or rep['min_clearance_mm'] < min_clr_mm:
            return False, float(rep['min_clearance_mm']), float(com_r['tip_angle_deg'])
        min_clr = min(min_clr, float(rep['min_clearance_mm']))
        min_tip = min(min_tip, float(com_r['tip_angle_deg']))
    return True, min_clr, min_tip


def _plan_safe_joint_segment(
    q_a: np.ndarray,
    q_b_raw: np.ndarray,
    q_home: np.ndarray,
    T_link0: np.ndarray,
    T_base: np.ndarray,
    pose_map: Sequence[float],
    poly_half: Tuple[float, float],
    dog_m: float,
    dog_mp: np.ndarray,
    kin: Zu7Kinematics,
    com_eval: WholeBodyCoM,
    aud: ComponentCollisionAuditor,
    min_clr_mm: float,
    prefer_outer_j1_rad: Optional[float] = None,
) -> Tuple[List[np.ndarray], float, float]:
    """规划两点间无外碰、无自碰、零失稳且优先外侧移动的机械臂关节过渡折线（直线 -> 外侧收肘中转 -> RRT-Connect）。"""
    q_b = _align_q_continuous(q_a, q_b_raw, kin, prefer_outer_j1_rad=prefer_outer_j1_rad)
    ok, c_min, t_min = _segment_is_safe(
        q_a, q_b, T_link0, T_base, pose_map, poly_half, dog_m, dog_mp,
        kin, com_eval, aud, min_clr_mm, step_rad=0.10,
    )
    if ok:
        return [q_a.copy(), q_b.copy()], c_min, t_min

    # 1. 尝试经外侧收肘中转位 / 安全收臂位 home_q / 肩肘微抬过渡位
    mid_q = 0.5 * (q_a + q_b)
    vias: List[np.ndarray] = [
        np.clip(mid_q + np.array([0.0, -0.25, 0.15, 0.0, 0.0, 0.0]), kin.q_lo + 0.02, kin.q_hi - 0.02),
        np.clip(mid_q + np.array([0.0, 0.25, -0.20, 0.0, 0.0, 0.0]), kin.q_lo + 0.02, kin.q_hi - 0.02),
        np.clip(np.array([mid_q[0], q_home[1], q_home[2], q_home[3], q_home[4], 0.0]), kin.q_lo + 0.02, kin.q_hi - 0.02),
    ]
    if prefer_outer_j1_rad is not None:
        vias.insert(0, np.clip(
            np.array([float(prefer_outer_j1_rad), q_home[1], q_home[2], q_home[3], q_home[4], 0.0]),
            kin.q_lo + 0.02, kin.q_hi - 0.02,
        ))
    vias.append(_align_q_continuous(q_a, q_home, kin, prefer_outer_j1_rad=prefer_outer_j1_rad))
    for qv in vias:
        qv = _align_q_continuous(q_a, qv, kin, prefer_outer_j1_rad=prefer_outer_j1_rad)
        ok1, c1, t1 = _segment_is_safe(
            q_a, qv, T_link0, T_base, pose_map, poly_half, dog_m, dog_mp,
            kin, com_eval, aud, min_clr_mm, step_rad=0.10,
        )
        if not ok1:
            continue
        qb_al = _align_q_continuous(qv, q_b, kin, prefer_outer_j1_rad=prefer_outer_j1_rad)
        ok2, c2, t2 = _segment_is_safe(
            qv, qb_al, T_link0, T_base, pose_map, poly_half, dog_m, dog_mp,
            kin, com_eval, aud, min_clr_mm, step_rad=0.10,
        )
        if ok2:
            return [q_a.copy(), qv, qb_al], min(c1, c2), min(t1, t2)

    # 1b. 三段紧凑收肘-外侧转腰-展臂
    t_a = np.clip(np.array([q_a[0], q_home[1], q_home[2], q_home[3], q_home[4], 0.0]), kin.q_lo + 0.02, kin.q_hi - 0.02)
    t_b = _align_q_continuous(t_a, np.clip(np.array([q_b[0], q_home[1], q_home[2], q_home[3], q_home[4], 0.0]), kin.q_lo + 0.02, kin.q_hi - 0.02), kin, prefer_outer_j1_rad=prefer_outer_j1_rad)
    qb_3 = _align_q_continuous(t_b, q_b, kin, prefer_outer_j1_rad=prefer_outer_j1_rad)
    ok_a, ca, ta_tip = _segment_is_safe(q_a, t_a, T_link0, T_base, pose_map, poly_half, dog_m, dog_mp, kin, com_eval, aud, min_clr_mm, step_rad=0.10)
    if ok_a:
        ok_m, cm, tm_tip = _segment_is_safe(t_a, t_b, T_link0, T_base, pose_map, poly_half, dog_m, dog_mp, kin, com_eval, aud, min_clr_mm, step_rad=0.10)
        if ok_m:
            ok_b, cb, tb_tip = _segment_is_safe(t_b, qb_3, T_link0, T_base, pose_map, poly_half, dog_m, dog_mp, kin, com_eval, aud, min_clr_mm, step_rad=0.10)
            if ok_b:
                return [q_a.copy(), t_a, t_b, qb_3], min(ca, cm, cb), min(ta_tip, tm_tip, tb_tip)

    # 2. 确定性 6-DoF RRT-Connect 兜底搜索（保证全量外碰 + 自碰均通过）
    rng = np.random.default_rng(2026)
    lo = np.maximum(kin.q_lo + 0.02, np.minimum(q_a, q_b) - 1.1)
    hi = np.minimum(kin.q_hi - 0.02, np.maximum(q_a, q_b) + 1.1)
    lo[5] = max(float(kin.q_lo[5]) + 0.02, math.radians(-230.0))
    hi[5] = min(float(kin.q_hi[5]) - 0.02, math.radians(20.0))

    tree_a: List[Tuple[np.ndarray, int]] = [(q_a.copy(), -1)]
    tree_b: List[Tuple[np.ndarray, int]] = [(q_b.copy(), -1)]
    step_ext = 0.40

    def _trace(tree: List[Tuple[np.ndarray, int]], idx: int) -> List[np.ndarray]:
        path = []
        cur = idx
        while cur >= 0:
            path.append(tree[cur][0])
            cur = tree[cur][1]
        path.reverse()
        return path

    for it in range(120):
        q_rand = q_b if (it % 5 == 0) else rng.uniform(lo, hi)
        ta, tb = (tree_a, tree_b) if (it % 2 == 0) else (tree_b, tree_a)
        dists = [float(np.linalg.norm(n[0] - q_rand)) for n in ta]
        near_i = int(np.argmin(dists))
        q_near = ta[near_i][0]
        diff = q_rand - q_near
        d_n = float(np.linalg.norm(diff))
        q_new = q_rand if d_n <= step_ext else (q_near + diff * (step_ext / max(d_n, 1e-9)))
        ok_e, _, _ = _segment_is_safe(
            q_near, q_new, T_link0, T_base, pose_map, poly_half, dog_m, dog_mp,
            kin, com_eval, aud, min_clr_mm, step_rad=0.18,
        )
        if not ok_e:
            continue
        new_i = len(ta)
        ta.append((q_new, near_i))

        dists_b = [float(np.linalg.norm(n[0] - q_new)) for n in tb]
        near_b = int(np.argmin(dists_b))
        ok_c, _, _ = _segment_is_safe(
            q_new, tb[near_b][0], T_link0, T_base, pose_map, poly_half, dog_m, dog_mp,
            kin, com_eval, aud, min_clr_mm, step_rad=0.18,
        )
        if ok_c:
            pa = _trace(ta, new_i)
            pb = _trace(tb, near_b)
            pb.reverse()
            full = (pa + pb) if (it % 2 == 0) else (list(reversed(pb)) + list(reversed(pa)))
            # 清理冗余共线折点并做最终精确加密复检
            clean = [full[0]]
            i_cur = 0
            while i_cur < len(full) - 1:
                j_try = len(full) - 1
                while j_try > i_cur + 1:
                    ok_s, _, _ = _segment_is_safe(
                        full[i_cur], full[j_try], T_link0, T_base, pose_map, poly_half,
                        dog_m, dog_mp, kin, com_eval, aud, min_clr_mm,
                    )
                    if ok_s:
                        break
                    j_try -= 1
                clean.append(full[j_try])
                i_cur = j_try
            # 计算最终最小间隙与稳定角
            c_all, t_all = 999.0, 90.0
            for k in range(len(clean) - 1):
                _, ck, tk = _segment_is_safe(
                    clean[k], clean[k + 1], T_link0, T_base, pose_map, poly_half,
                    dog_m, dog_mp, kin, com_eval, aud, min_clr_mm,
                )
                c_all = min(c_all, ck)
                t_all = min(t_all, tk)
            return clean, c_all, t_all

    # 若全部启发式与 RRT-Connect 均无法找到 0 碰撞且 0 重心失稳的安全过渡路径，严禁伪造安全指标，明确返回失败
    return None, -1.0, 0.0


def _densify_joint_polyline(knots: Sequence[np.ndarray], max_step_rad: float = 0.22) -> List[List[float]]:
    """将关节折线按 max_step_rad 均匀插值加密为可供下游控制器直接下发的过渡轨迹。"""
    if not knots:
        return []
    out: List[List[float]] = [[round(float(v), 6) for v in knots[0]]]
    for k in range(len(knots) - 1):
        qa, qb = np.asarray(knots[k], dtype=np.float64), np.asarray(knots[k + 1], dtype=np.float64)
        max_d = float(np.max(np.abs(qb - qa)))
        if max_d < 1e-4:
            continue
        n_sub = max(1, int(math.ceil(max_d / max_step_rad)))
        for s in range(1, n_sub + 1):
            t = s / float(n_sub)
            q = (1.0 - t) * qa + t * qb
            out.append([round(float(v), 6) for v in q])
    return out


def plan_station_capture_viewpoints(
    station_id_prefix: str,
    pose_map: Sequence[float],
    T_base: np.ndarray,
    T_link0: np.ndarray,
    T_l0_inv: np.ndarray,
    T_wp_map: np.ndarray,
    poly_half: Tuple[float, float],
    dog_m: float,
    dog_mp: np.ndarray,
    seam_pts_map: np.ndarray,
    surface_features: Dict[str, np.ndarray],
    cfg: Dict[str, Any],
    kin: Zu7Kinematics,
    torch_g: BentTorchSensorModel,
    com_eval: WholeBodyCoM,
    aud: ComponentCollisionAuditor,
    q_next_weld_hint: Optional[Sequence[float]] = None,
    u_outer_dog: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """为单个焊接站位规划 n 个高覆盖率、高几何特征的点云采集配准点位与无碰机械臂过渡轨迹。"""
    rc = cfg.get('registration_capture', {})
    req_n = max(1, min(12, int(rc.get('num_viewpoints', 4))))
    roi_radius = float(rc.get('local_roi_radius_m', 0.90))
    feat_w = float(rc.get('feature_weight', 0.45))
    min_view_ang_rad = math.radians(float(rc.get('min_view_angle_deg', 15.0)))
    dwell_sec = float(rc.get('dwell_sec_per_view', 0.60))

    min_clr_mm = float(cfg['collision']['min_fcl_clearance_mm'])
    min_sv = float(cfg['arm_model']['min_singularity_sv'])
    q_home = np.radians(np.asarray(cfg['robot']['home_q_deg'], dtype=np.float64))

    all_pts = surface_features['pts']
    all_norms = surface_features['norms']
    all_sal = surface_features['salience']

    p_sh = T_link0[:3, 3] + T_link0[:3, 2] * kin.D1

    # 1. 构建本站旋转不变局部配准 ROI（按到本站负责焊缝的精确 3D 欧氏距离 <= roi_radius 筛选，排除背向底板面）
    d_to_seam_all: Optional[np.ndarray] = None
    if len(seam_pts_map) > 0:
        s_tree = cKDTree(seam_pts_map)
        d_to_seam_all, _ = s_tree.query(all_pts, k=1)
        in_box = (d_to_seam_all <= roi_radius) & (all_norms[:, 2] > -0.45)
    else:
        d_sh = np.linalg.norm(all_pts - p_sh[None, :], axis=1)
        in_box = (d_sh <= 1.25) & (all_norms[:, 2] > -0.45)

    roi_idxs = np.nonzero(in_box)[0]
    if len(roi_idxs) < 20:
        d_sh = np.linalg.norm(all_pts - p_sh[None, :], axis=1)
        roi_idxs = np.argsort(d_sh)[:min(200, len(all_pts))]

    roi_pts = all_pts[roi_idxs]
    roi_norms = all_norms[roi_idxs]
    roi_sal = all_sal[roi_idxs].copy()

    # 靠近本站焊缝周边的表面特征给予额外配准显著度加权（确保点云配准直接锚定焊缝附近筋板/拐角）
    if d_to_seam_all is not None and len(roi_pts) > 0:
        d_to_seam = d_to_seam_all[roi_idxs]
        near_boost = 0.28 * np.exp(-(d_to_seam / 0.18) ** 2)
        roi_sal = np.clip(roi_sal + near_boost, 0.05, 1.0)

    # 2. 从 ROI 中挑选空间分散的高显著度锚点作为候选观察目标
    d_roi_sh = np.linalg.norm(roi_pts - p_sh[None, :], axis=1)
    reach_lim = float(cfg['arm_model']['nominal_reach_m']) + torch_g.capture_range_max_m + 0.05
    near_mask = d_roi_sh <= reach_lim
    anchor_pool = np.nonzero(near_mask)[0]
    if len(anchor_pool) == 0:
        anchor_pool = np.argsort(d_roi_sh)[:min(40, len(roi_pts))]

    def _pick_diverse_anchors(pool_idxs: np.ndarray, k_anchors: int) -> List[int]:
        if len(pool_idxs) <= k_anchors:
            return [int(i) for i in pool_idxs]
        chosen = [int(pool_idxs[int(np.argmax(roi_sal[pool_idxs]))])]
        while len(chosen) < k_anchors:
            c_pts = roi_pts[chosen]
            # 对每个候选点计算到已选锚点的最近距离，兼顾高显著度与空间覆盖分散度
            d_mat = np.linalg.norm(roi_pts[pool_idxs][:, None, :] - c_pts[None, :, :], axis=2)
            min_d = np.min(d_mat, axis=1)
            score = min_d * (0.45 + 0.55 * roi_sal[pool_idxs])
            best_pos = int(np.argmax(score))
            best_i = int(pool_idxs[best_pos])
            if best_i in chosen:
                break
            chosen.append(best_i)
        return chosen

    def _collect_valid_candidates(
        anchor_idxs: Sequence[int],
        az_degs: Sequence[float],
        dist_list: Sequence[float],
        roll_degs: Sequence[float],
        use_arm_dir: bool = False,
    ) -> List[Dict[str, Any]]:
        valid_list: List[Dict[str, Any]] = []
        up_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        T_base_inv = inv_T(T_base)
        for ai in anchor_idxs:
            p_tgt = roi_pts[ai]
            n_tgt = roi_norms[ai]
            # 基础观察方向：由目标指向肩部上方，并与局部法向融合以正对特征面
            v_arm = unit((p_sh + np.array([0.0, 0.0, 0.34])) - p_tgt)
            v_blend = unit(0.55 * n_tgt + 0.45 * v_arm)
            base_dirs = [v_blend, v_arm] if use_arm_dir else [v_blend]
            for v_b in base_dirs:
                for az_d in az_degs:
                    v_dir = unit(rodrigues(v_b, up_w, math.radians(az_d)))
                    if float(v_dir[2]) < 0.08 or float(np.dot(v_dir, n_tgt)) < 0.12:
                        continue
                    for d_work in dist_list:
                        o_cam = p_tgt + d_work * v_dir
                        # 快速肩部臂展预筛（避免无效 IK 调用）
                        sh_dist = float(np.linalg.norm(o_cam - p_sh))
                        if sh_dist < 0.14 or sh_dist > 1.04 or o_cam[2] < 0.14:
                            continue
                        # 目标中心视线无遮挡预检
                        if not _ray_unobstructed(o_cam, p_tgt, aud):
                            continue

                        best_for_view = None
                        for r_deg in roll_degs:
                            T_map_sen = _build_camera_frame(o_cam, -v_dir, math.radians(r_deg))
                            sols = torch_g.solve_ik_for_sensor_pose(T_l0_inv @ T_map_sen, q_ref=q_home)
                            if not sols:
                                continue
                            for q_raw, _ in sols:
                                q_sol = _unwrap_j6_wall_free(q_raw, kin)
                                if not kin.within_soft_limits(q_sol):
                                    continue
                                if kin.linear_jacobian_sv_min(q_sol) < min_sv:
                                    continue
                                links = kin.fk_links(q_sol)
                                if not aud.fast_esdf_prefilter(T_link0, T_base_inv, links):
                                    continue
                                com_r = com_eval.evaluate(
                                    com_eval.compute_com(dog_m, dog_mp, T_link0, links),
                                    pose_map, poly_half, phase='work',
                                )
                                if not com_r['ok']:
                                    continue
                                rep = aud.audit_pose(
                                    T_link0, T_base, q_sol,
                                    check_fov=False, is_scan=True,
                                    early_stop_mm=min_clr_mm, use_esdf_skip=False,
                                )
                                if rep['collision'] or rep['min_clearance_mm'] < min_clr_mm:
                                    continue
                                clr = float(rep['min_clearance_mm'])
                                tip = float(com_r['tip_angle_deg'])
                                score_q = min(clr, 40.0) + 0.25 * min(tip, 45.0) - 0.8 * float(np.linalg.norm(q_sol - q_home))
                                if best_for_view is None or score_q > best_for_view[0]:
                                    best_for_view = (score_q, q_sol, T_map_sen, clr, tip, float(com_r['d_margin_m']))
                            if best_for_view is not None and best_for_view[3] >= 10.0:
                                break

                        if best_for_view is None:
                            continue
                        _, q_sol, T_map_sen, clr, tip, mgn = best_for_view
                        vis_mask = _eval_viewpoint_visibility(T_map_sen, roi_pts, roi_norms, torch_g, aud)
                        vis_cnt = int(np.sum(vis_mask))
                        if vis_cnt < 3:
                            continue
                        feat_score = float(np.mean(roi_sal[vis_mask]))
                        valid_list.append({
                            'q_rad': q_sol,
                            'T_map_sensor': T_map_sen,
                            'target_pt_map': p_tgt.copy(),
                            'view_dir': v_dir.copy(),
                            'working_dist_m': float(d_work),
                            'fcl_clearance_mm': clr,
                            'tip_angle_deg': tip,
                            'margin_m': mgn,
                            'vis_mask': vis_mask,
                            'vis_cnt': vis_cnt,
                            'feature_score': feat_score,
                        })
        return valid_list

    wd = torch_g.capture_working_dist_m
    r_lo = max(torch_g.capture_range_min_m + 0.04, wd - 0.10)
    r_hi = min(torch_g.capture_range_max_m - 0.06, wd + 0.14)

    anchors = _pick_diverse_anchors(anchor_pool, max(12, req_n * 3))
    cands = _collect_valid_candidates(
        anchors,
        az_degs=[0.0, 30.0, -30.0],
        dist_list=[round(r_hi, 4), round(wd, 4)],
        roll_degs=[0.0, 90.0, -90.0, 180.0],
        use_arm_dir=False,
    )

    # 若一次采样合法视点不足 req_n（例如空间极窄的深腔站位），扩大方位/俯仰与锚点再扫一轮
    if len(cands) < req_n:
        anchors2 = _pick_diverse_anchors(anchor_pool, max(24, req_n * 5))
        more = _collect_valid_candidates(
            anchors2,
            az_degs=[-50.0, -18.0, 18.0, 50.0],
            dist_list=[round(r_lo, 4), round(0.5 * (r_lo + wd), 4), round(wd, 4), round(r_hi, 4)],
            roll_degs=[0.0, 45.0, -45.0, 90.0, -90.0, 135.0, -135.0, 180.0],
            use_arm_dir=True,
        )
        cands.extend(more)

    # 3. 子模贪心选择 req_n 个高覆盖率、高几何特征、视角互补的采集点位
    n_roi = max(1, len(roi_pts))
    tot_sal = float(np.sum(roi_sal)) + 1e-9
    covered_mask = np.zeros(len(roi_pts), dtype=bool)
    selected: List[Dict[str, Any]] = []
    used_idxs: set = set()

    for _ in range(min(req_n, len(cands))):
        best_pick = None
        for idx_c, c in enumerate(cands):
            if idx_c in used_idxs:
                continue
            new_mask = c['vis_mask'] & (~covered_mask)
            new_cov_gain = float(np.sum(new_mask)) / n_roi
            new_sal_gain = float(np.sum(roi_sal[new_mask])) / tot_sal
            # 视差与位置分散奖励：鼓励不同位置/视角观测（避免 n 个点扎堆在完全同一位姿）
            div_bonus = 1.0
            if selected:
                min_pos_d = min(
                    float(np.linalg.norm(c['T_map_sensor'][:3, 3] - s['T_map_sensor'][:3, 3]))
                    for s in selected
                )
                min_ang = min(
                    math.acos(max(-1.0, min(1.0, float(np.dot(c['view_dir'], s['view_dir'])))))
                    for s in selected
                )
                if min_pos_d < 0.035 and min_ang < min_view_ang_rad:
                    div_bonus = 0.08
                elif min_ang >= min_view_ang_rad:
                    div_bonus = 1.15
            # 兼顾新增覆盖、新增特征显著度与单点自身高质量（当所有可见点已饱和时仍能选出优质互补视角）
            raw_obj = (
                (1.0 - feat_w) * new_cov_gain
                + feat_w * new_sal_gain
                + 0.06 * (c['vis_cnt'] / n_roi) * (0.4 + 0.6 * c['feature_score'])
                + 0.002 * min(c['fcl_clearance_mm'], 40.0)
            ) * div_bonus
            if best_pick is None or raw_obj > best_pick[0]:
                best_pick = (raw_obj, idx_c, c)

        if best_pick is None:
            break
        _, pick_i, pick_c = best_pick
        used_idxs.add(pick_i)
        selected.append(pick_c)
        covered_mask |= pick_c['vis_mask']

    # 4. 关节空间最优顺次排序（兼顾从 home_q 出发短程 + 末点 CAPn 紧邻阶段三首条焊缝 WELD1，消除采后大甩臂）
    j1_outer: Optional[float] = None
    if u_outer_dog is not None:
        arm_xy = np.asarray(cfg['robot']['dog_to_arm_xyz_m'][:2], dtype=np.float64)
        j1_outer = find_outer_side_j1_rad(u_outer_dog, inv_T(T_base), T_link0, arm_xy, kin, float(q_home[0]))

    q_weld_hint = np.asarray(q_next_weld_hint, dtype=np.float64) if q_next_weld_hint is not None else None
    ordered: List[Dict[str, Any]] = []
    n_sel = len(selected)
    if 0 < n_sel <= 6:
        # 枚举全排列（n=4 仅 24 种，耗时 < 0.3 ms），全局最优最小化 home -> CAP1..CAPn -> WELD1 总关节行程
        best_perm_cost = 1e18
        best_perm_qs: List[np.ndarray] = []
        best_perm_idx: Tuple[int, ...] = tuple(range(n_sel))
        for perm in itertools.permutations(range(n_sel)):
            q_c = q_home.copy()
            cost = 0.0
            qs_tmp: List[np.ndarray] = []
            for idx_p in perm:
                q_al = _align_q_continuous(q_c, selected[idx_p]['q_rad'], kin, prefer_outer_j1_rad=j1_outer)
                # J1 转动权重略高，优先减少底座大范围甩动
                dq = q_al - q_c
                cost += float(math.sqrt(1.6 * dq[0] * dq[0] + float(np.dot(dq[1:], dq[1:]))))
                qs_tmp.append(q_al)
                q_c = q_al
            if q_weld_hint is not None:
                q_w_al = _align_q_continuous(q_c, q_weld_hint, kin, prefer_outer_j1_rad=j1_outer)
                dq_w = q_w_al - q_c
                # 强化末视点 CAPn 与 WELD1 衔接权重，确保采集结束即就近顺滑切入焊接
                cost += 1.35 * float(math.sqrt(2.0 * dq_w[0] * dq_w[0] + float(np.dot(dq_w[1:], dq_w[1:]))))
            if cost < best_perm_cost:
                best_perm_cost = cost
                best_perm_idx = perm
                best_perm_qs = qs_tmp
        for idx_p, q_al in zip(best_perm_idx, best_perm_qs):
            item = selected[idx_p]
            item['q_rad'] = q_al
            ordered.append(item)
    else:
        rem = list(selected)
        last_item = None
        if q_weld_hint is not None and len(rem) >= 2:
            # 将与 WELD1 最近的采集点留到最后执行
            best_end = min(
                range(len(rem)),
                key=lambda k: float(np.linalg.norm(_align_q_continuous(rem[k]['q_rad'], q_weld_hint, kin) - rem[k]['q_rad'])),
            )
            last_item = rem.pop(best_end)
        q_cur = q_home.copy()
        while rem:
            best_k = min(
                range(len(rem)),
                key=lambda k: float(np.linalg.norm(_align_q_continuous(q_cur, rem[k]['q_rad'], kin, prefer_outer_j1_rad=j1_outer) - q_cur)),
            )
            item = rem.pop(best_k)
            item['q_rad'] = _align_q_continuous(q_cur, item['q_rad'], kin, prefer_outer_j1_rad=j1_outer)
            ordered.append(item)
            q_cur = item['q_rad'].copy()
        if last_item is not None:
            last_item['q_rad'] = _align_q_continuous(q_cur, last_item['q_rad'], kin, prefer_outer_j1_rad=j1_outer)
            ordered.append(last_item)

    # 5. 串联收臂位 -> 各采集点位的无外碰/无自碰/防失稳且外侧优先的机械臂关节过渡轨迹
    trans_knots: List[np.ndarray] = [q_home.copy()]
    connected_ordered: List[Dict[str, Any]] = []
    min_clr_all = 999.0
    min_tip_all = 90.0
    q_prev = q_home.copy()
    for item in ordered:
        seg_knots, c_seg, t_seg = _plan_safe_joint_segment(
            q_prev, item['q_rad'], q_home, T_link0, T_base,
            pose_map, poly_half, dog_m, dog_mp, kin, com_eval, aud, min_clr_mm,
            prefer_outer_j1_rad=j1_outer,
        )
        if not seg_knots:
            # 该采集点无法在满足 FCL 与 3D 重心稳定前提下安全到达，剔除以杜绝动画失稳或穿模
            continue
        # 用实际对齐后的终点同步更新该视点关节角
        item['q_rad'] = seg_knots[-1].copy()
        connected_ordered.append(item)
        trans_knots.extend(seg_knots[1:])
        min_clr_all = min(min_clr_all, item['fcl_clearance_mm'], c_seg)
        min_tip_all = min(min_tip_all, item['tip_angle_deg'], t_seg)
        q_prev = item['q_rad'].copy()

    ordered = connected_ordered
    transition_traj = _densify_joint_polyline(trans_knots, max_step_rad=0.16) if ordered else []

    # 6. 打包序列化 CaptureViewpoint 列表（严格同时提供 workpiece_frame 主基准与 map 冗余核验位姿）
    viewpoints_out: List[Dict[str, Any]] = []
    cum_mask = np.zeros(len(roi_pts), dtype=bool)
    for k, item in enumerate(ordered, start=1):
        q = item['q_rad']
        links = kin.fk_links(q)
        T_map_6 = T_link0 @ links['Link_6']
        T_map_sen = T_map_6 @ torch_g.T_6_sensor
        T_map_tcp = T_map_6 @ torch_g.T_6_tcp
        T_wp_sen = T_wp_map @ T_map_sen
        T_wp_tcp = T_wp_map @ T_map_tcp
        p_tgt_map = item['target_pt_map']
        p_tgt_wp = map_pt_to_wp(T_wp_map, p_tgt_map)

        cum_mask |= item['vis_mask']
        single_pct = round(100.0 * item['vis_cnt'] / n_roi, 1)
        cum_pct = round(100.0 * int(np.sum(cum_mask)) / n_roi, 1)

        viewpoints_out.append({
            'view_id': f'{station_id_prefix}-CAP{k}',
            'order': k,
            'camera_pose_wp': T_to_pose6d_dict(T_wp_sen),
            'tcp_pose_wp': T_to_pose6d_dict(T_wp_tcp),
            'camera_pose_map': T_to_pose6d_dict(T_map_sen),
            'tcp_pose_map': T_to_pose6d_dict(T_map_tcp),
            'target_pt_wp_m': [round(float(v), 5) for v in p_tgt_wp],
            'target_pt_map_m': [round(float(v), 5) for v in p_tgt_map],
            'q_rad': [round(float(v), 6) for v in q],
            'q_deg': [round(float(math.degrees(v)), 3) for v in q],
            'working_dist_m': round(float(item['working_dist_m']), 4),
            'fcl_clearance_mm': round(float(item['fcl_clearance_mm']), 3),
            'tip_angle_deg': round(float(item['tip_angle_deg']), 2),
            'single_coverage_pct': single_pct,
            'cumulative_coverage_pct': cum_pct,
            'feature_score': round(float(item['feature_score']), 3),
            'visible_surface_pts': int(item['vis_cnt']),
        })

    final_cov_pct = round(100.0 * int(np.sum(cum_mask)) / n_roi, 1) if viewpoints_out else 0.0
    mean_feat = round(float(np.mean([v['feature_score'] for v in viewpoints_out])), 3) if viewpoints_out else 0.0
    est_dur = round(len(viewpoints_out) * (dwell_sec + 0.9), 2) if viewpoints_out else 0.0

    return {
        'requested_n': req_n,
        'planned_n': len(viewpoints_out),
        'camera_fov_h_deg': round(torch_g.capture_fov_h_deg, 2),
        'camera_fov_v_deg': round(torch_g.capture_fov_v_deg, 2),
        'camera_range_m': [round(torch_g.capture_range_min_m, 4), round(torch_g.capture_range_max_m, 4)],
        'roi_surface_pts': int(len(roi_pts)),
        'cumulative_coverage_pct': final_cov_pct,
        'mean_feature_score': mean_feat,
        'estimated_duration_sec': est_dur,
        'viewpoints': viewpoints_out,
        'transition_trajectory_q_rad': transition_traj,
        'min_fcl_clearance_mm': round(float(min_clr_all if viewpoints_out else 999.0), 3),
        'min_tip_angle_deg': round(float(min_tip_all if viewpoints_out else 90.0), 2),
    }
