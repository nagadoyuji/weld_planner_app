"""
================================================================================
文件：client_qt/animation_engine.py
用途：Qt 客户端 3D 动画时间轴生成与逐帧运动学/质心解算器。
支持两种播放模式：
  1. full_mission（全流程回放）：
     出发位 → 2D A* 避障行进 → 低姿衔接位 → 平滑切换最佳站姿 → 探入站位 →
     按工艺顺序逐缝执行精配准扫描（home → ready_pose → scan_start → 10mm 连续扫描
     + 动态红色激光扇面 → scan_end → retreat_pose）→ 归位收臂 → 恢复站立 → 下一站；
  2. single_seam_scan（单焊缝精配准扫描独立预览 —— 重点交互）：
     点击左侧/3D 中任意可达焊缝，立即切至对应站位与最佳站姿，仅针对该焊缝的精配准
     关键点与 10 mm 连续扫描轨迹循环演示，实时输出激光扫过的动态覆盖曲线、当前
     sensor/TCP 坐标、Zu7 6 轴关节角、FCL 间隙与整机 3D 质心稳定状态。
================================================================================
"""
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.collision import SelfCollisionChecker
from core.kinematics_zu7 import Zu7Kinematics
from core.nav2d import compute_oriented_obb_2d, extract_env_obbs_2d, outward_dir, pt_in_boxes, staging_pose
from core.q2b_posture import (
    STANCE_MODES,
    WholeBodyCoM,
    interpolate_stance_pose,
    make_stance_state,
)
from core.station_transit_planner import unwrap_joint_vec_to_ref
from core.torch_sensor import BentTorchSensorModel
from core.transforms import T_to_pose6d_dict, make_T, rpy_to_rot, smoothstep, wrap_pi
from shared.mission_models import MissionPlan, SeamScanTask, StationCapturePlan, WeldStation, WeldTask

DT_FRAME = 0.04  # 25 Hz 基准离散帧步长（倍速由播放定时器调节）


@dataclass
class FrameState:
    """单帧完整渲染与仪表状态快照。"""

    frame_idx: int
    t_sec: float
    phase: str
    phase_zh: str
    station_id: str
    stance: str
    task_id: str
    seam_id: str
    weld_order: int
    dog6: np.ndarray
    legs: Dict[str, float]
    q_arm: np.ndarray
    poly_half_xy: Tuple[float, float]
    laser_on: bool
    scan_standoff_m: float
    fcl_clearance_mm: float
    scanned_pts_map: List[List[float]]
    completed_seam_ids: List[str]
    sensor_pose_wp: Optional[Dict[str, Any]] = None
    tcp_pose_wp: Optional[Dict[str, Any]] = None
    weld_reach_summary: Optional[Dict[str, Any]] = None
    # 阶段二：点云采集 3D 视锥体可视化状态
    capture_frustum_on: bool = False
    capture_working_dist_m: float = 0.24
    capture_target_map: Optional[List[float]] = None
    capture_view_summary: Optional[Dict[str, Any]] = None
    # 阶段三：机械臂连续焊接电弧与已焊曲线状态
    weld_arc_on: bool = False
    welded_pts_map: List[List[float]] = field(default_factory=list)


class MissionAnimationBuilder:
    """将 MissionPlan 编译为确定性帧序列，并实时计算每帧 3D 质心稳定指标。"""

    def __init__(self, cfg: Dict[str, Any], plan: MissionPlan):
        self.cfg = cfg
        self.plan = plan
        # 将本次方案实际采用的裕度门禁同步到播放态运动学与重心评价器，保证 HUD 状态色与规划门禁一致
        pp = plan.metadata.planning_params or {}
        if 'min_tip_angle_deg' in pp:
            v_tip = float(pp['min_tip_angle_deg'])
            cfg.setdefault('stability', {})['weld_scan_min_tip_angle_deg'] = v_tip
            cfg['stability']['hud_warn_tip_angle_deg'] = max(v_tip + 2.0, float(cfg['stability'].get('hud_warn_tip_angle_deg', 21.0)))
        if 'min_com_margin_m' in pp:
            v_mgn = float(pp['min_com_margin_m'])
            cfg.setdefault('stability', {})['weld_scan_min_margin_m'] = v_mgn
            cfg['stability']['hud_warn_margin_m'] = max(v_mgn + 0.03, float(cfg['stability'].get('hud_warn_margin_m', 0.11)))

        self.kin = Zu7Kinematics.from_config(cfg)
        self.torch_g = BentTorchSensorModel(cfg, self.kin)
        self.self_checker = SelfCollisionChecker(cfg, self.kin, self.torch_g)
        self.com_eval = WholeBodyCoM(cfg, self.torch_g.payload_mass_kg, self.torch_g.payload_centroid_m)
        self.arm_xyz = np.asarray(cfg['robot']['dog_to_arm_xyz_m'], dtype=np.float64)
        self.arm_rpy = np.asarray(cfg['robot']['dog_to_arm_rpy_rad'], dtype=np.float64)
        self.base_off = np.asarray(cfg['arm_model']['kinematics'].get('base_offset_m', [0.0, 0.0, 0.0]), dtype=np.float64)
        self.home_q = np.radians(np.asarray(cfg['robot']['home_q_deg'], dtype=np.float64))
        self.T_mount = make_T(rpy_to_rot(*self.arm_rpy), self.arm_xyz) @ make_T(np.eye(3), self.base_off)
        self.standoff_m = float(pp.get('scan_standoff_m', 0.185))
        self.dog_safe_r = float(pp.get('dog_safe_radius_m', cfg['collision']['dog_safe_radius_m']))

        # 提取当前方案内全部工件与车间障碍的精确 2D 旋转 OBB（用于任意旋转角下的外撤与衔接位）
        self.obs_boxes: List[Tuple[float, float, float, float, float]] = []
        for wid, wsum in plan.workpieces.items():
            T_mw = np.asarray(wsum.T_map_workpiece.matrix_4x4, dtype=np.float64)
            obb, _ = compute_oriented_obb_2d(wsum.bbox_min_wp_m, wsum.bbox_max_wp_m, T_mw, scale=1.0)
            self.obs_boxes.append(obb)
        self.obs_boxes.extend(extract_env_obbs_2d(cfg))

    def _path_self_collision_free(
        self,
        qs: Sequence[np.ndarray],
        min_clr_mm: float = 4.0,
        dog6: Optional[np.ndarray] = None,
        legs: Optional[Dict[str, float]] = None,
        poly: Optional[Tuple[float, float]] = None,
    ) -> bool:
        """检查离散关节路径的每一个点是否均满足无内部自碰撞（以及可选的 84.6 kg 整机 3D 重心稳定）。"""
        dm, dp, T_link0, pose_xyyaw = None, None, None, None
        if dog6 is not None and legs is not None and poly is not None:
            x, y, z, yaw, pitch, roll = [float(v) for v in dog6]
            T_base = make_T(rpy_to_rot(roll, pitch, yaw), [x, y, z])
            T_link0 = T_base @ self.T_mount
            dm, dp = self.com_eval.precompute_dog(T_base, legs)
            pose_xyyaw = (x, y, yaw)

        for q in qs:
            hit, _, _ = self.self_checker.check_q(q, min_clr_mm=min_clr_mm, is_scan=True, early_stop=True)
            if hit:
                return False
            if T_link0 is not None and dm is not None and dp is not None and pose_xyyaw is not None and poly is not None:
                com_r = self.com_eval.evaluate(
                    self.com_eval.compute_com(dm, dp, T_link0, self.kin.fk_links(q)),
                    pose_xyyaw, poly, phase='work',
                )
                if not com_r['ok']:
                    return False
        return True

    def _sample_polyline_q(self, waypoints: Sequence[np.ndarray], n_total: int) -> List[np.ndarray]:
        """将若干关节关键点按等步长平滑插值为 n_total 帧（不含起点、含终点）。"""
        if len(waypoints) < 2:
            return [waypoints[-1].copy()]
        n_segs = len(waypoints) - 1
        per_seg = [max(3, n_total // n_segs) for _ in range(n_segs)]
        out: List[np.ndarray] = []
        for si in range(n_segs):
            qa, qb = waypoints[si], waypoints[si + 1]
            cnt = per_seg[si]
            for k in range(1, cnt + 1):
                out.append(qa + (qb - qa) * smoothstep(k / float(cnt)))
        return out

    def _edge_self_collision_free(
        self,
        qa: np.ndarray,
        qb: np.ndarray,
        min_clr_mm: float = 4.0,
        max_step: float = 0.12,
        dog6: Optional[np.ndarray] = None,
        legs: Optional[Dict[str, float]] = None,
        poly: Optional[Tuple[float, float]] = None,
    ) -> bool:
        """以 <= max_step (rad) 细密步距检验关节直线段 [qa, qb] 全程无内部自碰撞及 3D 重心稳定。"""
        dist = float(np.max(np.abs(qb - qa)))
        n_sub = max(2, int(math.ceil(dist / max_step)))
        pts = [qa + (qb - qa) * (k / float(n_sub)) for k in range(1, n_sub + 1)]
        return self._path_self_collision_free(pts, min_clr_mm=min_clr_mm, dog6=dog6, legs=legs, poly=poly)

    def _rrt_connect_self_free(
        self,
        qa: np.ndarray,
        qb: np.ndarray,
        min_clr_mm: float = 4.0,
        dog6: Optional[np.ndarray] = None,
        legs: Optional[Dict[str, float]] = None,
        poly: Optional[Tuple[float, float]] = None,
    ) -> Optional[List[np.ndarray]]:
        """轻量确定性 6-DoF 关节空间 RRT-Connect（同时满足无自碰与 3D 重心稳定，仅在回退时触发）。"""
        rng = np.random.default_rng(42)
        lo = self.kin.q_lo_hard + 0.02
        hi = self.kin.q_hi_hard - 0.02
        step = 0.35

        # 若起止点中存在贴近门禁的合法姿态，避免首步误拒
        _, d_a, _ = self.self_checker.check_q(qa, min_clr_mm=min_clr_mm, is_scan=True, early_stop=False)
        _, d_b, _ = self.self_checker.check_q(qb, min_clr_mm=min_clr_mm, is_scan=True, early_stop=False)
        eff_clr = min(min_clr_mm, max(3.5, min(d_a, d_b) - 0.05))

        tree_a: List[Tuple[np.ndarray, int]] = [(qa.copy(), -1)]
        tree_b: List[Tuple[np.ndarray, int]] = [(qb.copy(), -1)]

        def _extend(tree: List[Tuple[np.ndarray, int]], target: np.ndarray) -> Tuple[str, int]:
            dists = [float(np.linalg.norm(n[0] - target)) for n in tree]
            ni = int(np.argmin(dists))
            q_near = tree[ni][0]
            diff = target - q_near
            d = float(np.linalg.norm(diff))
            if d < 1e-6:
                return 'reached', ni
            q_new = target.copy() if d <= step else (q_near + diff * (step / d))
            q_new = np.clip(q_new, lo, hi)
            if not self._edge_self_collision_free(q_near, q_new, min_clr_mm=eff_clr, dog6=dog6, legs=legs, poly=poly):
                return 'trapped', ni
            tree.append((q_new, ni))
            return ('reached' if d <= step else 'advanced'), len(tree) - 1

        def _connect(tree: List[Tuple[np.ndarray, int]], target: np.ndarray) -> Tuple[str, int]:
            st, idx = 'advanced', -1
            for _ in range(30):
                st, idx = _extend(tree, target)
                if st != 'advanced':
                    break
            return st, idx

        def _trace(tree: List[Tuple[np.ndarray, int]], idx: int) -> List[np.ndarray]:
            path = []
            while idx >= 0:
                path.append(tree[idx][0])
                idx = tree[idx][1]
            path.reverse()
            return path

        q_open = np.radians([0.0, 118.0, -120.0, 92.0, 90.0, 0.0])
        box_lo = np.maximum(lo, np.minimum(np.minimum(qa, qb), q_open) - 1.2)
        box_hi = np.minimum(hi, np.maximum(np.maximum(qa, qb), q_open) + 1.2)

        swapped = False
        for it in range(350):
            if it % 6 == 0:
                q_rand = q_open.copy()
                q_rand[0] = float(0.5 * (qa[0] + qb[0]))
            elif it % 2 == 0:
                q_rand = rng.uniform(box_lo, box_hi)
            else:
                q_rand = rng.uniform(lo, hi)

            ta, tb = (tree_b, tree_a) if swapped else (tree_a, tree_b)
            st_a, idx_a = _extend(ta, q_rand)
            if st_a != 'trapped':
                st_b, idx_b = _connect(tb, ta[idx_a][0])
                if st_b == 'reached':
                    pa = _trace(ta, idx_a)
                    pb = _trace(tb, idx_b)
                    pb.reverse()
                    raw = (pa + pb[1:]) if not swapped else (list(reversed(pb)) + list(reversed(pa))[1:])
                    cur = list(raw)
                    for _ in range(25):
                        if len(cur) <= 2:
                            break
                        i = int(rng.integers(0, len(cur) - 2))
                        j = int(rng.integers(i + 2, len(cur)))
                        if self._edge_self_collision_free(cur[i], cur[j], min_clr_mm=eff_clr, dog6=dog6, legs=legs, poly=poly):
                            cur = cur[:i + 1] + cur[j:]
                    return cur
            swapped = not swapped
        return None

    def _build_safe_arm_transition(
        self,
        qa: np.ndarray,
        qb: np.ndarray,
        n_steps: int,
        mode: str = 'direct',
        dog6: Optional[np.ndarray] = None,
        legs: Optional[Dict[str, float]] = None,
        poly: Optional[Tuple[float, float]] = None,
    ) -> List[np.ndarray]:
        """构造从 qa 到 qb 的无内部自碰撞且整机 3D 重心稳定的平滑关节过渡路径（用于无规划过渡轨迹时的回退）。

        分层策略：
          1. 优先直接/安全展收臂插值（同时校验自碰与 3D 重心稳定）；
          2. 紧凑收肘中转（原位收肘 -> 紧凑转腰 -> 目标展臂 / home_q 中转）；
          3. 手腕/肘部展开安全中继；
          4. 确定性 6-DoF 关节空间 RRT-Connect + 拉直平滑。
        """
        if mode == 'unfold':
            cand_direct = [self._safe_interp_arm(qa, qb, k / float(n_steps), unfold=True) for k in range(1, n_steps + 1)]
        elif mode == 'fold':
            cand_direct = [self._safe_interp_arm(qa, qb, k / float(n_steps), unfold=False) for k in range(1, n_steps + 1)]
        else:
            cand_direct = [qa + (qb - qa) * smoothstep(k / float(n_steps)) for k in range(1, n_steps + 1)]

        if self._path_self_collision_free(cand_direct, dog6=dog6, legs=legs, poly=poly):
            return cand_direct

        # 启发式 0（最稳）：紧凑收肘中转（彻底避免伸直大臂横甩引发重心失稳）
        q_tuck_a = np.array([qa[0], self.home_q[1], self.home_q[2], self.home_q[3], self.home_q[4], 0.0], dtype=np.float64)
        q_tuck_b = np.array([qb[0], self.home_q[1], self.home_q[2], self.home_q[3], self.home_q[4], 0.0], dtype=np.float64)
        q_tuck_m = np.array([0.5 * (qa[0] + qb[0]), self.home_q[1], self.home_q[2], self.home_q[3], self.home_q[4], 0.0], dtype=np.float64)
        q_home_al = unwrap_joint_vec_to_ref(qa, self.home_q, self.kin)
        for wps in (
            [qa, q_tuck_m, qb],
            [qa, q_tuck_a, q_tuck_b, qb],
            [qa, q_home_al, qb],
            [qa, q_tuck_a, q_home_al, q_tuck_b, qb],
        ):
            cand = self._sample_polyline_q(wps, max(n_steps, 18))
            if self._path_self_collision_free(cand, dog6=dog6, legs=legs, poly=poly):
                return cand

        # 启发式 1：分步手腕/肘部展开安全中继（先展肘或先摆手腕避开 Link_3/Link_4）
        q_hub = np.array([0.5 * (qa[0] + qb[0]), math.radians(108.0), math.radians(-110.0), math.radians(94.0), math.radians(90.0), 0.0])
        for j5_safe in (math.radians(90.0), math.radians(-90.0)):
            q_open_a = qa.copy(); q_open_a[4] = j5_safe; q_open_a[5] = 0.0
            q_open_b = qb.copy(); q_open_b[4] = j5_safe; q_open_b[5] = 0.0
            q_j5_b = qb.copy(); q_j5_b[5] = 0.0
            q_j6_b = qb.copy(); q_j6_b[4] = j5_safe
            for wps in (
                [qa, q_open_a, q_open_b, qb],
                [qa, q_open_a, q_j5_b, qb],
                [qa, q_open_a, q_j6_b, qb],
                [qa, q_hub, qb],
                [qa, q_open_a, q_hub, q_open_b, qb],
                [qa, q_open_a, q_home_al, q_open_b, qb],
            ):
                cand = self._sample_polyline_q(wps, max(n_steps, 20))
                if self._path_self_collision_free(cand, dog6=dog6, legs=legs, poly=poly):
                    return cand

        # 启发式 2：经由对齐后的 home_q 折叠中转
        if mode == 'direct':
            p1 = [self._safe_interp_arm(qa, q_home_al, k / 10.0, unfold=False) for k in range(1, 11)]
            p2 = [self._safe_interp_arm(q_home_al, qb, k / 12.0, unfold=True) for k in range(1, 13)]
            cand_home = p1 + p2
            if self._path_self_collision_free(cand_home, dog6=dog6, legs=legs, poly=poly):
                return cand_home

        # 完备回退 3：确定性 6-DoF 关节空间 RRT-Connect + 拉直平滑
        rrt_wps = self._rrt_connect_self_free(qa, qb, min_clr_mm=4.0, dog6=dog6, legs=legs, poly=poly)
        if rrt_wps is not None:
            cand_rrt = self._sample_polyline_q(rrt_wps, max(n_steps, 18))
            if self._path_self_collision_free(cand_rrt, dog6=dog6, legs=legs, poly=poly):
                return cand_rrt
            dense: List[np.ndarray] = []
            for si in range(len(rrt_wps) - 1):
                pa, pb = rrt_wps[si], rrt_wps[si + 1]
                ns = max(3, int(math.ceil(float(np.max(np.abs(pb - pa))) / 0.10)))
                for k in range(1, ns + 1):
                    dense.append(pa + (pb - pa) * (k / float(ns)))
            if dense and self._path_self_collision_free(dense, dog6=dog6, legs=legs, poly=poly):
                return dense

        return cand_direct

    def _safe_interp_arm(self, qa: np.ndarray, qb: np.ndarray, s: float, unfold: bool = True) -> np.ndarray:
        """安全臂展/收臂插值：先在折叠态旋转 J1 再展臂（收回时先折叠再回转 J1），避免高重心侧甩失稳。"""
        if unfold:
            if s < 0.35:
                u = smoothstep(s / 0.35)
                q = qa.copy()
                q[0] = qa[0] + (qb[0] - qa[0]) * u
                return q
            u = smoothstep((s - 0.35) / 0.65)
            q = qa + (qb - qa) * u
            q[0] = qb[0]
            return q
        else:
            if s < 0.65:
                u = smoothstep(s / 0.65)
                q = qa + (qb - qa) * u
                q[0] = qa[0]
                return q
            u = smoothstep((s - 0.65) / 0.35)
            q = qb.copy()
            q[0] = qa[0] + (qb[0] - qa[0]) * u
            return q

    def _align_j6_no_wall(self, q_ref_j6: float, q_target_j6: float) -> float:
        """在 J6 硬限位 [-2π, +2π] 内选择与 q_ref_j6 同连通安全区（不跨越 +90°+360k 线缆碰撞墙）的等价角。"""
        lo6 = float(self.kin.q_lo_hard[5])
        hi6 = float(self.kin.q_hi_hard[5])
        walls = [math.radians(90.0 + 360.0 * k) for k in (-2, -1, 0, 1, 2)]

        def _crosses_wall(a: float, b: float) -> bool:
            mn, mx = min(a, b), max(a, b)
            return any(mn - 0.15 <= w <= mx + 0.15 for w in walls)

        cands = []
        for k in (-2, -1, 0, 1, 2):
            v = float(q_target_j6) + k * 2.0 * math.pi
            if lo6 - 1e-4 <= v <= hi6 + 1e-4:
                cands.append((_crosses_wall(q_ref_j6, v), abs(v - q_ref_j6), v))
        if not cands:
            return float(q_target_j6)
        cands.sort(key=lambda x: (x[0], x[1]))
        return float(cands[0][2])

    def _append_task_frames(
        self,
        frames: List[FrameState],
        st: WeldStation,
        task: SeamScanTask,
        dog6: np.ndarray,
        legs: Dict[str, float],
        poly: Tuple[float, float],
        q_cur: np.ndarray,
        completed_seams: List[str],
        include_return_home: bool = False,
    ) -> np.ndarray:
        """追加单条焊缝的 ready -> scan_start -> 10mm 扫描 -> scan_end -> retreat 帧序列。"""
        q_ready = np.asarray(task.key_poses.ready_pose.q_rad, dtype=np.float64)
        q_start = np.asarray(task.key_poses.scan_start.q_rad, dtype=np.float64)
        q_end = np.asarray(task.key_poses.scan_end.q_rad, dtype=np.float64)
        q_retreat = np.asarray(task.key_poses.retreat_pose.q_rad, dtype=np.float64)
        # 对整段任务的 J6 统一施加相同的 2π 等价偏移，确保不跨越 J6=+90° 线缆自碰禁区墙
        j6_aligned = self._align_j6_no_wall(float(q_cur[5]), float(q_ready[5]))
        j6_shift = j6_aligned - float(q_ready[5])
        if abs(j6_shift) > 1e-4:
            q_ready = q_ready.copy(); q_ready[5] += j6_shift
            q_start = q_start.copy(); q_start[5] += j6_shift
            q_end = q_end.copy(); q_end[5] += j6_shift
            q_retreat = q_retreat.copy(); q_retreat[5] += j6_shift
        wps = task.scan_trajectory.waypoints
        w_reach = task.weld_reachability.model_dump(mode='json')
        sd = float(task.scan_trajectory.standoff_m)

        def _push(phase: str, phase_zh: str, q_val: np.ndarray, laser_on: bool, clr_mm: float,
                  scanned_pts: List[List[float]], sen_wp=None, tcp_wp=None) -> None:
            idx = len(frames)
            frames.append(FrameState(
                frame_idx=idx,
                t_sec=round(idx * DT_FRAME, 3),
                phase=phase,
                phase_zh=phase_zh,
                station_id=st.station_id,
                stance=st.stance.value,
                task_id=task.task_id,
                seam_id=task.seam_id,
                weld_order=task.weld_order,
                dog6=dog6.copy(),
                legs=dict(legs),
                q_arm=q_val.copy(),
                poly_half_xy=poly,
                laser_on=laser_on,
                scan_standoff_m=sd,
                fcl_clearance_mm=float(clr_mm),
                scanned_pts_map=list(scanned_pts),
                completed_seam_ids=list(completed_seams),
                sensor_pose_wp=sen_wp,
                tcp_pose_wp=tcp_wp,
                weld_reach_summary=w_reach,
            ))

        # 1. 移动到扫描准备位 ready_pose（强制经过内部自碰撞安全路径校验）
        from_home = float(np.linalg.norm(q_cur[:5] - self.home_q[:5])) < 0.05
        n_ap = 18 if from_home else 12
        ap_path = self._build_safe_arm_transition(q_cur, q_ready, n_ap, mode='unfold' if from_home else 'direct')
        for q_k in ap_path:
            _push('READY_APPROACH', f'前往准备位 #{task.weld_order} {task.seam_id}', q_k, False,
                  task.key_poses.ready_pose.fcl_clearance_mm, [],
                  task.key_poses.ready_pose.sensor_pose_wp.model_dump(mode='json'),
                  task.key_poses.ready_pose.tcp_pose_wp.model_dump(mode='json'))

        # 2. 准备位下探到扫描起点 scan_start
        for k in range(1, 9):
            u = smoothstep(k / 8.0)
            q_k = q_ready + (q_start - q_ready) * u
            _push('SCAN_DESCEND', f'就位扫描起点 #{task.weld_order} {task.seam_id}', q_k, True,
                  task.key_poses.scan_start.fcl_clearance_mm, [],
                  task.key_poses.scan_start.sensor_pose_wp.model_dump(mode='json'),
                  task.key_poses.scan_start.tcp_pose_wp.model_dump(mode='json'))

        # 3. 沿 10 mm 等弧长路径连续扫描（激光扇面全程开启 + 动态累计扫描曲线）
        swept: List[List[float]] = []
        sub_steps = 2 if len(wps) <= 25 else 1
        for wi, wp in enumerate(wps):
            swept.append(list(wp.seam_pt_map_m))
            q_wp = np.asarray(wp.q_rad, dtype=np.float64)
            if abs(j6_shift) > 1e-4:
                q_wp = q_wp.copy(); q_wp[5] += j6_shift
            sen_d = wp.sensor_pose_wp.model_dump(mode='json')
            tcp_d = wp.tcp_pose_wp.model_dump(mode='json')
            if wi == 0 or sub_steps == 1:
                _push('FINE_SCAN', f'IL-PF170 连续扫描 #{task.weld_order} {task.seam_id} ({wi + 1}/{len(wps)})',
                      q_wp, True, wp.fcl_clearance_mm, swept, sen_d, tcp_d)
            else:
                q_prev = np.asarray(wps[wi - 1].q_rad, dtype=np.float64)
                if abs(j6_shift) > 1e-4:
                    q_prev = q_prev.copy(); q_prev[5] += j6_shift
                for sk in range(1, sub_steps + 1):
                    u = sk / float(sub_steps)
                    _push('FINE_SCAN', f'IL-PF170 连续扫描 #{task.weld_order} {task.seam_id} ({wi + 1}/{len(wps)})',
                          q_prev + (q_wp - q_prev) * u, True, wp.fcl_clearance_mm, swept, sen_d, tcp_d)

        if task.seam_id not in completed_seams:
            completed_seams.append(task.seam_id)

        # 4. 扫描结束抬升至 retreat_pose
        for k in range(1, 9):
            u = smoothstep(k / 8.0)
            q_k = q_end + (q_retreat - q_end) * u
            _push('SCAN_RETREAT', f'扫描完成撤回 #{task.weld_order} {task.seam_id}', q_k, False,
                  task.key_poses.retreat_pose.fcl_clearance_mm, swept,
                  task.key_poses.retreat_pose.sensor_pose_wp.model_dump(mode='json'),
                  task.key_poses.retreat_pose.tcp_pose_wp.model_dump(mode='json'))

        if include_return_home:
            q_home_dst = self.home_q.copy()
            q_home_dst[5] = self._align_j6_no_wall(float(q_retreat[5]), float(self.home_q[5]))
            ret_path = self._build_safe_arm_transition(q_retreat, q_home_dst, 15, mode='fold')
            for q_k in ret_path:
                _push('ARM_HOME', '机械臂折叠归位', q_k, False, st.min_fcl_clearance_mm, swept)
            return q_home_dst.copy()

        return q_retreat

    def _append_capture_frames(
        self,
        frames: List[FrameState],
        st: WeldStation,
        cap: StationCapturePlan,
        dog6: np.ndarray,
        legs: Dict[str, float],
        poly: Tuple[float, float],
        q_cur: np.ndarray,
        completed_seams: List[str],
    ) -> np.ndarray:
        """阶段二：追加本站 n 个高覆盖/高特征点云采集点位与无碰过渡轨迹帧序列。"""
        if not cap.viewpoints:
            return q_cur

        def _push_cap(
            phase: str,
            phase_zh: str,
            q_val: np.ndarray,
            frustum_on: bool,
            wd_m: float,
            clr_mm: float,
            vp_obj=None,
        ) -> None:
            idx = len(frames)
            frames.append(FrameState(
                frame_idx=idx,
                t_sec=round(idx * DT_FRAME, 3),
                phase=phase,
                phase_zh=phase_zh,
                station_id=st.station_id,
                stance=st.stance.value,
                task_id=vp_obj.view_id if vp_obj else f'{st.station_id}-CAP',
                seam_id='',
                weld_order=0,
                dog6=dog6.copy(),
                legs=dict(legs),
                q_arm=q_val.copy(),
                poly_half_xy=poly,
                laser_on=False,
                scan_standoff_m=wd_m,
                fcl_clearance_mm=float(clr_mm),
                scanned_pts_map=[],
                completed_seam_ids=list(completed_seams),
                sensor_pose_wp=vp_obj.camera_pose_wp.model_dump(mode='json') if vp_obj else None,
                tcp_pose_wp=vp_obj.tcp_pose_wp.model_dump(mode='json') if vp_obj else None,
                capture_frustum_on=frustum_on,
                capture_working_dist_m=float(wd_m),
                capture_target_map=list(vp_obj.target_pt_map_m) if (frustum_on and vp_obj) else None,
                capture_view_summary={
                    'view_id': vp_obj.view_id,
                    'order': vp_obj.order,
                    'planned_n': cap.planned_n,
                    'requested_n': cap.requested_n,
                    'single_coverage_pct': vp_obj.single_coverage_pct,
                    'cumulative_coverage_pct': vp_obj.cumulative_coverage_pct,
                    'feature_score': vp_obj.feature_score,
                    'working_dist_m': vp_obj.working_dist_m,
                } if vp_obj else None,
            ))

        # 若规划器已输出经 17 部件 FCL 校验的过渡轨迹，优先沿该安全路径分段串联并逐点驻留采集
        traj_pts = [np.asarray(q, dtype=np.float64) for q in cap.transition_trajectory_q_rad]
        cursor = 0
        for vi, vp in enumerate(cap.viewpoints):
            q_vp = np.asarray(vp.q_rad, dtype=np.float64)
            q_vp = q_vp.copy()
            q_vp[5] = self._align_j6_no_wall(float(q_cur[5]), float(q_vp[5]))

            seg_qs: List[np.ndarray] = []
            # 尝试在 transition_trajectory_q_rad 中找到对应的下一个锚点索引
            hit_idx = -1
            if traj_pts and cursor < len(traj_pts):
                for ti in range(cursor, len(traj_pts)):
                    if float(np.max(np.abs(traj_pts[ti][:5] - q_vp[:5]))) < 0.03:
                        hit_idx = ti
                        break
            if hit_idx > cursor:
                raw_seg = [q_cur.copy()] + [traj_pts[k].copy() for k in range(cursor + 1, hit_idx + 1)]
                # 对齐末端 J6 并校验每步零内部自碰与整机 3D 重心稳定
                for k in range(1, len(raw_seg)):
                    raw_seg[k][5] = self._align_j6_no_wall(float(raw_seg[k - 1][5]), float(raw_seg[k][5]))
                if self._path_self_collision_free(raw_seg, dog6=dog6, legs=legs, poly=poly):
                    seg_qs = raw_seg[1:]
                cursor = hit_idx

            if not seg_qs:
                from_home = (vi == 0 and float(np.linalg.norm(q_cur[:5] - self.home_q[:5])) < 0.05)
                seg_qs = self._build_safe_arm_transition(
                    q_cur, q_vp, 14 if from_home else 10, mode='unfold' if from_home else 'direct',
                    dog6=dog6, legs=legs, poly=poly,
                )

            for q_k in seg_qs:
                _push_cap(
                    'CAPTURE_MOVE',
                    f'阶段二 · 移至采集点 {vp.order}/{cap.planned_n} ({vp.view_id})',
                    q_k, False, vp.working_dist_m, vp.fcl_clearance_mm, vp,
                )
            q_cur = seg_qs[-1].copy()

            # 在该采集点位驻留拍摄点云（开启 3D 相机视锥体高亮显示）
            for _ in range(9):
                _push_cap(
                    'CAPTURE_SHOT',
                    f'阶段二 · 点云采集 {vp.order}/{cap.planned_n} | 累计覆 {vp.cumulative_coverage_pct}% · 特征 {vp.feature_score:.2f}',
                    q_cur, True, vp.working_dist_m, vp.fcl_clearance_mm, vp,
                )

        return q_cur

    @staticmethod
    def _expand_verified_transit_qs(waypoints_q: Sequence[Sequence[float]], max_step: float = 0.11) -> List[np.ndarray]:
        """将规划器验证通过的空程过渡路点按线性细步展开为播放帧序列（严格停留在已验折线上，不偏离安全走廊）。"""
        arr = [np.asarray(q, dtype=np.float64) for q in waypoints_q]
        if len(arr) < 2:
            return arr
        out: List[np.ndarray] = []
        for k in range(len(arr) - 1):
            qa, qb = arr[k], arr[k + 1]
            d = float(np.max(np.abs(qb - qa)))
            n_sub = max(1, int(math.ceil(d / max_step)))
            for s in range(1, n_sub + 1):
                out.append(qa + (qb - qa) * (s / float(n_sub)))
        return out

    def _append_weld_task_frames(
        self,
        frames: List[FrameState],
        st: WeldStation,
        task: WeldTask,
        dog6: np.ndarray,
        legs: Dict[str, float],
        poly: Tuple[float, float],
        q_cur: np.ndarray,
        completed_seams: List[str],
        include_return_home: bool = False,
    ) -> np.ndarray:
        """阶段三：追加单条焊缝的【空程过渡 -> approach -> weld_start -> 等弧长施焊 -> weld_end -> retract -> 归位】帧序列。"""
        q_app = np.asarray(task.approach_pose.q_rad, dtype=np.float64)
        q_start = np.asarray(task.weld_start.q_rad, dtype=np.float64)
        q_end = np.asarray(task.weld_end.q_rad, dtype=np.float64)
        q_ret = np.asarray(task.retract_pose.q_rad, dtype=np.float64)
        wps = task.weld_trajectory.waypoints

        # 检查是否可直接回放后端 100% 精确验证的空程过渡轨迹（全流程回放无缝命中）
        tr = task.transit_from_prev
        use_planned_transit = (
            tr is not None
            and len(tr.waypoints_q_rad) >= 2
            and float(np.max(np.abs(np.asarray(tr.waypoints_q_rad[0], dtype=np.float64) - q_cur))) < 0.08
            and float(np.max(np.abs(np.asarray(tr.waypoints_q_rad[-1], dtype=np.float64) - q_app))) < 0.08
        )

        # 回退场景（如单缝跳选预览或旧版缓存方案）：整段同步按 2π 周期就近对齐 J1/J5/J6 消除 360° 甩臂
        shifts = np.zeros(6, dtype=np.float64)
        if not use_planned_transit:
            all_q_list = [q_app, q_start, q_end, q_ret] + [np.asarray(w.q_rad, dtype=np.float64) for w in wps]
            q_mat = np.vstack(all_q_list)
            for j in (0, 4, 5):
                j_min, j_max = float(np.min(q_mat[:, j])), float(np.max(q_mat[:, j]))
                cands = []
                for k in (-2, -1, 0, 1, 2):
                    delta = k * 2.0 * math.pi
                    if (j_min + delta) >= self.kin.q_lo[j] - 1e-5 and (j_max + delta) <= self.kin.q_hi[j] + 1e-5:
                        if j == 5:
                            v_al = self._align_j6_no_wall(float(q_cur[5]), float(q_app[5]) + delta)
                            if abs(v_al - (float(q_app[5]) + delta)) > 0.1:
                                continue
                        cands.append(k)
                if cands:
                    best_k = min(cands, key=lambda k: abs((float(q_app[j]) + k * 2.0 * math.pi) - float(q_cur[j])))
                    shifts[j] = best_k * 2.0 * math.pi
            if float(np.max(np.abs(shifts))) > 1e-4:
                q_app = q_app + shifts
                q_start = q_start + shifts
                q_end = q_end + shifts
                q_ret = q_ret + shifts

        w_summary = {
            'min_fcl_clearance_mm': task.min_fcl_clearance_mm,
            'min_tip_angle_deg': task.min_tip_angle_deg,
            'roll_deg': task.roll_deg,
            'work_angle_deg': task.work_angle_deg,
            'wire_stickout_m': task.wire_stickout_m,
            'num_waypoints': task.weld_trajectory.num_waypoints,
        }

        def _push_w(
            phase: str,
            phase_zh: str,
            q_val: np.ndarray,
            arc_on: bool,
            clr_mm: float,
            welded_pts: List[List[float]],
            tcp_wp=None,
        ) -> None:
            idx = len(frames)
            frames.append(FrameState(
                frame_idx=idx,
                t_sec=round(idx * DT_FRAME, 3),
                phase=phase,
                phase_zh=phase_zh,
                station_id=st.station_id,
                stance=st.stance.value,
                task_id=task.task_id,
                seam_id=task.seam_id,
                weld_order=task.weld_order,
                dog6=dog6.copy(),
                legs=dict(legs),
                q_arm=q_val.copy(),
                poly_half_xy=poly,
                laser_on=False,
                scan_standoff_m=self.standoff_m,
                fcl_clearance_mm=float(clr_mm),
                scanned_pts_map=[],
                completed_seam_ids=list(completed_seams),
                tcp_pose_wp=tcp_wp,
                weld_reach_summary=w_summary,
                weld_arc_on=arc_on,
                welded_pts_map=list(welded_pts),
            ))

        # 1. 安全过渡至焊前趋近位 approach_pose（优先直接回放规划器 100% FCL+CoM 校验通过的空程轨迹）
        app_tcp = task.approach_pose.tcp_pose_wp.model_dump(mode='json')
        if use_planned_transit and tr is not None:
            ap_path = self._expand_verified_transit_qs(tr.waypoints_q_rad, max_step=0.11)
            tr_clr = float(tr.min_fcl_clearance_mm)
            for q_k in ap_path:
                _push_w('WELD_TRANSIT', f'阶段三 · 空程过渡 #{task.weld_order} {task.seam_id}', q_k, False, tr_clr, [], app_tcp)
        else:
            from_home = float(np.linalg.norm(q_cur[:5] - self.home_q[:5])) < 0.05
            ap_path = self._build_safe_arm_transition(
                q_cur, q_app, 14 if from_home else 12, mode='unfold' if from_home else 'direct',
                dog6=dog6, legs=legs, poly=poly,
            )
            for q_k in ap_path:
                _push_w('WELD_APPROACH', f'阶段三 · 焊前趋近 #{task.weld_order} {task.seam_id}', q_k, False, task.approach_pose.fcl_clearance_mm, [], app_tcp)

        # 2. 趋近位下探至起弧点 weld_start
        start_tcp = task.weld_start.tcp_pose_wp.model_dump(mode='json')
        for k in range(1, 8):
            u = smoothstep(k / 7.0)
            _push_w('WELD_DESCEND', f'阶段三 · 下探起弧 #{task.weld_order} {task.seam_id}', q_app + (q_start - q_app) * u, False, task.weld_start.fcl_clearance_mm, [], start_tcp)

        # 3. 沿等弧长焊接轨迹连续施焊（电弧开启 + 焊道高亮推进）
        welded: List[List[float]] = []
        sub_steps = 2 if len(wps) <= 24 else 1
        has_shift = float(np.max(np.abs(shifts))) > 1e-4
        for wi, wp in enumerate(wps):
            welded.append(list(wp.seam_pt_map_m))
            q_wp = np.asarray(wp.q_rad, dtype=np.float64)
            if has_shift:
                q_wp = q_wp + shifts
            tcp_d = wp.tcp_pose_wp.model_dump(mode='json')
            if wi == 0 or sub_steps == 1:
                _push_w('WELD_EXEC', f'阶段三 · 连续施焊 #{task.weld_order} {task.seam_id} ({wi + 1}/{len(wps)})', q_wp, True, wp.fcl_clearance_mm, welded, tcp_d)
            else:
                q_prev = np.asarray(wps[wi - 1].q_rad, dtype=np.float64)
                if has_shift:
                    q_prev = q_prev + shifts
                for sk in range(1, sub_steps + 1):
                    u = sk / float(sub_steps)
                    _push_w('WELD_EXEC', f'阶段三 · 连续施焊 #{task.weld_order} {task.seam_id} ({wi + 1}/{len(wps)})', q_prev + (q_wp - q_prev) * u, True, wp.fcl_clearance_mm, welded, tcp_d)

        if task.seam_id not in completed_seams:
            completed_seams.append(task.seam_id)

        # 4. 收弧安全撤回至 retract_pose
        ret_tcp = task.retract_pose.tcp_pose_wp.model_dump(mode='json')
        for k in range(1, 8):
            u = smoothstep(k / 7.0)
            _push_w('WELD_RETREAT', f'阶段三 · 收弧撤回 #{task.weld_order} {task.seam_id}', q_end + (q_ret - q_end) * u, False, task.retract_pose.fcl_clearance_mm, welded, ret_tcp)

        if include_return_home:
            rh = st.return_home_transit
            if (
                rh is not None
                and len(rh.waypoints_q_rad) >= 2
                and float(np.max(np.abs(np.asarray(rh.waypoints_q_rad[0], dtype=np.float64) - q_ret))) < 0.08
            ):
                ret_path = self._expand_verified_transit_qs(rh.waypoints_q_rad, max_step=0.11)
                rh_clr = float(rh.min_fcl_clearance_mm)
                for q_k in ret_path:
                    _push_w('ARM_HOME', '阶段三 · 安全折叠归位', q_k, False, rh_clr, welded)
                return ret_path[-1].copy()

            q_home_dst = unwrap_joint_vec_to_ref(q_ret, self.home_q, self.kin)
            ret_path = self._build_safe_arm_transition(
                q_ret, q_home_dst, 14, mode='fold', dog6=dog6, legs=legs, poly=poly,
            )
            for q_k in ret_path:
                _push_w('ARM_HOME', '阶段三 · 安全折叠归位', q_k, False, st.min_fcl_clearance_mm, welded)
            return q_home_dst.copy()

        return q_ret

    def build_full_mission_frames(self) -> List[FrameState]:
        """构建完整三阶段全流程回放帧序列（阶段一导航 → 阶段二 n 点采集 → 阶段三焊接 → 归位）。"""
        frames: List[FrameState] = []
        cur_pose = np.asarray(self.plan.start_pose_map_xyyaw, dtype=np.float64)
        cur_mode = 'stand'
        completed_seams: List[str] = []

        dog6_0, legs_0, poly_0 = make_stance_state(cur_pose, cur_mode)
        frames.append(FrameState(
            frame_idx=0, t_sec=0.0, phase='READY', phase_zh='待命出发',
            station_id='START', stance='stand', task_id='', seam_id='', weld_order=0,
            dog6=dog6_0, legs=legs_0, q_arm=self.home_q.copy(), poly_half_xy=poly_0,
            laser_on=False, scan_standoff_m=self.standoff_m, fcl_clearance_mm=99.0,
            scanned_pts_map=[], completed_seam_ids=[],
        ))

        for st in self.plan.weld_stations:
            dst_pose = np.asarray(st.dog_pose_map_xyyaw, dtype=np.float64)
            dst_mode = st.stance.value
            dst_out = outward_dir(dst_pose, self.obs_boxes)
            dst_stage = staging_pose(dst_pose, dst_out, self.obs_boxes)

            # 1. 沿 2D A* 避障路径点行进至目标衔接位（收臂、stand 站姿，贴边段保持航向防刮碰）
            path_pts = [np.asarray(p, dtype=np.float64) for p in st.transit_from_prev_map_xy]
            if not path_pts:
                path_pts = [cur_pose[:2].copy(), dst_stage[:2].copy()]
            # 末端若为低姿探入点，先只走到衔接位
            dock_dist = float(np.linalg.norm(dst_pose[:2] - dst_stage[:2]))
            transit_pts = path_pts[:-1] if (dock_dist > 1e-2 and len(path_pts) >= 2) else path_pts

            run_pose = cur_pose.copy()
            for pi in range(len(transit_pts) - 1):
                p0, p1 = transit_pts[pi], transit_pts[pi + 1]
                seg_d = float(np.linalg.norm(p1 - p0))
                if seg_d < 1e-3:
                    continue
                in_tight = pt_in_boxes(p0[0], p0[1], self.obs_boxes, self.dog_safe_r + 0.02) or pt_in_boxes(
                    p1[0], p1[1], self.obs_boxes, self.dog_safe_r + 0.02
                )
                seg_yaw = float(run_pose[2]) if in_tight else math.atan2(p1[1] - p0[1], p1[0] - p0[0])
                # 仅在安全开阔区先原地转向
                dyaw = wrap_pi(seg_yaw - float(run_pose[2]))
                if (not in_tight) and abs(dyaw) > 0.08:
                    n_rot = max(4, int(abs(dyaw) / 0.14))
                    y0 = float(run_pose[2])
                    for k in range(1, n_rot + 1):
                        y_k = wrap_pi(y0 + dyaw * smoothstep(k / float(n_rot)))
                        d6, lgs, pl = make_stance_state((p0[0], p0[1], y_k), 'stand')
                        frames.append(FrameState(
                            frame_idx=len(frames), t_sec=round(len(frames) * DT_FRAME, 3),
                            phase='TRANSIT', phase_zh=f'转向前往 {st.station_id}',
                            station_id=st.station_id, stance='stand', task_id='', seam_id='', weld_order=0,
                            dog6=d6, legs=lgs, q_arm=self.home_q.copy(), poly_half_xy=pl,
                            laser_on=False, scan_standoff_m=self.standoff_m, fcl_clearance_mm=99.0,
                            scanned_pts_map=[], completed_seam_ids=list(completed_seams),
                        ))
                    run_pose[2] = seg_yaw

                n_mv = max(4, int(seg_d / 0.055))
                for k in range(1, n_mv + 1):
                    u = k / float(n_mv)
                    px = p0[0] + (p1[0] - p0[0]) * u
                    py = p0[1] + (p1[1] - p0[1]) * u
                    d6, lgs, pl = make_stance_state((px, py, float(run_pose[2])), 'stand')
                    frames.append(FrameState(
                        frame_idx=len(frames), t_sec=round(len(frames) * DT_FRAME, 3),
                        phase='TRANSIT', phase_zh=f'2D 避障行进至 {st.station_id}',
                        station_id=st.station_id, stance='stand', task_id='', seam_id='', weld_order=0,
                        dog6=d6, legs=lgs, q_arm=self.home_q.copy(), poly_half_xy=pl,
                        laser_on=False, scan_standoff_m=self.standoff_m, fcl_clearance_mm=99.0,
                        scanned_pts_map=[], completed_seam_ids=list(completed_seams),
                    ))
                run_pose = np.array([p1[0], p1[1], float(run_pose[2])], dtype=np.float64)

            # 2. 在衔接位对齐目标朝向并平滑切换至最佳站姿
            n_st = 14
            for k in range(1, n_st + 1):
                d6, lgs, pl = interpolate_stance_pose(run_pose, 'stand', dst_stage, dst_mode, smoothstep(k / float(n_st)))
                frames.append(FrameState(
                    frame_idx=len(frames), t_sec=round(len(frames) * DT_FRAME, 3),
                    phase='STANCE_SWITCH', phase_zh=f'切换站姿 {st.station_id} [{st.stance_zh}]',
                    station_id=st.station_id, stance=dst_mode, task_id='', seam_id='', weld_order=0,
                    dog6=d6, legs=lgs, q_arm=self.home_q.copy(), poly_half_xy=pl,
                    laser_on=False, scan_standoff_m=self.standoff_m, fcl_clearance_mm=99.0,
                    scanned_pts_map=[], completed_seam_ids=list(completed_seams),
                ))

            # 3. 若需要低姿悬挑探入，保持目标站姿直线探入目标站位
            if dock_dist > 1e-2:
                n_dk = max(6, int(dock_dist / 0.035))
                for k in range(1, n_dk + 1):
                    d6, lgs, pl = interpolate_stance_pose(dst_stage, dst_mode, dst_pose, dst_mode, smoothstep(k / float(n_dk)))
                    frames.append(FrameState(
                        frame_idx=len(frames), t_sec=round(len(frames) * DT_FRAME, 3),
                        phase='LOW_DOCK', phase_zh=f'低姿探入站位 {st.station_id}',
                        station_id=st.station_id, stance=dst_mode, task_id='', seam_id='', weld_order=0,
                        dog6=d6, legs=lgs, q_arm=self.home_q.copy(), poly_half_xy=pl,
                        laser_on=False, scan_standoff_m=self.standoff_m, fcl_clearance_mm=99.0,
                        scanned_pts_map=[], completed_seam_ids=list(completed_seams),
                    ))

            # 4. 到站执行阶段二（每站 n 个高特征点云采集）-> 阶段三（机械臂连续焊接轨迹）
            st_dog6, st_legs, st_poly = make_stance_state(dst_pose, dst_mode)
            q_cur = self.home_q.copy()
            if st.capture_plan is not None and st.capture_plan.viewpoints:
                q_cur = self._append_capture_frames(
                    frames, st, st.capture_plan, st_dog6, st_legs, st_poly, q_cur, completed_seams,
                )

            if st.weld_tasks:
                for ti, wtask in enumerate(st.weld_tasks):
                    is_last = (ti == len(st.weld_tasks) - 1)
                    q_cur = self._append_weld_task_frames(
                        frames, st, wtask, st_dog6, st_legs, st_poly, q_cur,
                        completed_seams, include_return_home=is_last,
                    )
            elif st.scan_tasks:
                for ti, task in enumerate(st.scan_tasks):
                    is_last = (ti == len(st.scan_tasks) - 1)
                    q_cur = self._append_task_frames(
                        frames, st, task, st_dog6, st_legs, st_poly, q_cur,
                        completed_seams, include_return_home=is_last,
                    )
            elif float(np.linalg.norm(q_cur[:5] - self.home_q[:5])) > 0.05:
                q_home_dst = self.home_q.copy()
                q_home_dst[5] = self._align_j6_no_wall(float(q_cur[5]), float(self.home_q[5]))
                for q_k in self._build_safe_arm_transition(q_cur, q_home_dst, 14, mode='fold'):
                    frames.append(FrameState(
                        frame_idx=len(frames), t_sec=round(len(frames) * DT_FRAME, 3),
                        phase='ARM_HOME', phase_zh='机械臂折叠归位',
                        station_id=st.station_id, stance=dst_mode, task_id='', seam_id='', weld_order=0,
                        dog6=st_dog6.copy(), legs=dict(st_legs), q_arm=q_k.copy(), poly_half_xy=st_poly,
                        laser_on=False, scan_standoff_m=self.standoff_m, fcl_clearance_mm=st.min_fcl_clearance_mm,
                        scanned_pts_map=[], completed_seam_ids=list(completed_seams),
                    ))

            # 5. 若曾低姿探入则直线退回衔接位，再平滑起立至 stand
            if dock_dist > 1e-2:
                n_dk = max(6, int(dock_dist / 0.035))
                for k in range(1, n_dk + 1):
                    d6, lgs, pl = interpolate_stance_pose(dst_pose, dst_mode, dst_stage, dst_mode, smoothstep(k / float(n_dk)))
                    frames.append(FrameState(
                        frame_idx=len(frames), t_sec=round(len(frames) * DT_FRAME, 3),
                        phase='LOW_UNDOCK', phase_zh=f'低姿退回衔接位 {st.station_id}',
                        station_id=st.station_id, stance=dst_mode, task_id='', seam_id='', weld_order=0,
                        dog6=d6, legs=lgs, q_arm=self.home_q.copy(), poly_half_xy=pl,
                        laser_on=False, scan_standoff_m=self.standoff_m, fcl_clearance_mm=99.0,
                        scanned_pts_map=[], completed_seam_ids=list(completed_seams),
                    ))
            if dst_mode != 'stand':
                for k in range(1, 12):
                    d6, lgs, pl = interpolate_stance_pose(dst_stage, dst_mode, dst_stage, 'stand', smoothstep(k / 11.0))
                    frames.append(FrameState(
                        frame_idx=len(frames), t_sec=round(len(frames) * DT_FRAME, 3),
                        phase='STAND_UP', phase_zh='恢复站立准备转站',
                        station_id=st.station_id, stance='stand', task_id='', seam_id='', weld_order=0,
                        dog6=d6, legs=lgs, q_arm=self.home_q.copy(), poly_half_xy=pl,
                        laser_on=False, scan_standoff_m=self.standoff_m, fcl_clearance_mm=99.0,
                        scanned_pts_map=[], completed_seam_ids=list(completed_seams),
                    ))
            cur_pose = dst_stage.copy()
            cur_mode = 'stand'

        return frames

    def build_single_seam_scan_frames(self, seam_id: str) -> List[FrameState]:
        """构建选中单条焊缝的独立三阶段预览帧序列（到站 → 阶段二采集配准 → 阶段三焊接该缝）。"""
        frames: List[FrameState] = []
        completed: List[str] = []
        for st in self.plan.weld_stations:
            matched_w = [t for t in st.weld_tasks if t.seam_id == seam_id]
            matched_s = [t for t in st.scan_tasks if t.seam_id == seam_id]
            if not matched_w and not matched_s:
                continue
            pose = np.asarray(st.dog_pose_map_xyyaw, dtype=np.float64)
            st_dog6, st_legs, st_poly = make_stance_state(pose, st.stance.value)
            q_cur = self.home_q.copy()
            first_t = matched_w[0] if matched_w else matched_s[0]
            for _ in range(5):
                frames.append(FrameState(
                    frame_idx=len(frames), t_sec=round(len(frames) * DT_FRAME, 3),
                    phase='STATION_READY', phase_zh=f'单缝预览 · 站位 {st.station_id} [{st.stance_zh}]',
                    station_id=st.station_id, stance=st.stance.value,
                    task_id=first_t.task_id, seam_id=seam_id, weld_order=first_t.weld_order,
                    dog6=st_dog6.copy(), legs=dict(st_legs), q_arm=self.home_q.copy(),
                    poly_half_xy=st_poly, laser_on=False, scan_standoff_m=self.standoff_m,
                    fcl_clearance_mm=st.min_fcl_clearance_mm, scanned_pts_map=[],
                    completed_seam_ids=list(completed),
                ))
            if st.capture_plan is not None and st.capture_plan.viewpoints:
                q_cur = self._append_capture_frames(
                    frames, st, st.capture_plan, st_dog6, st_legs, st_poly, q_cur, completed,
                )
            if matched_w:
                for ti, wtask in enumerate(matched_w):
                    q_cur = self._append_weld_task_frames(
                        frames, st, wtask, st_dog6, st_legs, st_poly, q_cur,
                        completed, include_return_home=(ti == len(matched_w) - 1),
                    )
            else:
                for ti, task in enumerate(matched_s):
                    q_cur = self._append_task_frames(
                        frames, st, task, st_dog6, st_legs, st_poly, q_cur,
                        completed, include_return_home=(ti == len(matched_s) - 1),
                    )
        return frames

    def evaluate_frame_kinematics_and_com(self, frame: FrameState) -> Dict[str, Any]:
        """实时计算单帧的 T_base、T_link0、Zu7 各连杆、传感器位姿与整机 3D 质心稳定指标。"""
        x, y, z, yaw, pitch, roll = [float(v) for v in frame.dog6]
        T_base = make_T(rpy_to_rot(roll, pitch, yaw), [x, y, z])
        T_link0 = T_base @ self.T_mount
        links = self.kin.fk_links(frame.q_arm)
        links_map = {lname: T_link0 @ Tl for lname, Tl in links.items()}
        T_map_6 = links_map['Link_6']
        T_map_sensor = T_map_6 @ self.torch_g.T_6_sensor
        T_map_tcp = T_map_6 @ self.torch_g.T_6_tcp

        dm, dp = self.com_eval.precompute_dog(T_base, frame.legs)
        com_w = self.com_eval.compute_com(dm, dp, T_link0, links)
        work_phases = (
            'CAPTURE_MOVE', 'CAPTURE_SHOT',
            'WELD_TRANSIT', 'WELD_APPROACH', 'WELD_DESCEND', 'WELD_EXEC', 'WELD_RETREAT', 'ARM_HOME',
            'READY_APPROACH', 'SCAN_DESCEND', 'FINE_SCAN', 'SCAN_RETREAT',
        )
        phase_type = 'work' if frame.phase in work_phases else 'static'
        com_res = self.com_eval.evaluate(com_w, (x, y, yaw), frame.poly_half_xy, phase=phase_type)

        return {
            'T_base': T_base,
            'T_link0': T_link0,
            'links_map': links_map,
            'T_map_6': T_map_6,
            'T_map_sensor': T_map_sensor,
            'T_map_tcp': T_map_tcp,
            'com': com_res,
        }
