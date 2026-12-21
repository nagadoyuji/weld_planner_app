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
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.kinematics_zu7 import Zu7Kinematics
from core.nav2d import extract_env_boxes_2d, outward_dir, pt_in_boxes, staging_pose
from core.q2b_posture import (
    STANCE_MODES,
    WholeBodyCoM,
    interpolate_stance_pose,
    make_stance_state,
)
from core.torch_sensor import BentTorchSensorModel
from core.transforms import T_to_pose6d_dict, make_T, rpy_to_rot, smoothstep, wrap_pi
from shared.mission_models import MissionPlan, SeamScanTask, WeldStation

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


class MissionAnimationBuilder:
    """将 MissionPlan 编译为确定性帧序列，并实时计算每帧 3D 质心稳定指标。"""

    def __init__(self, cfg: Dict[str, Any], plan: MissionPlan):
        self.cfg = cfg
        self.plan = plan
        self.kin = Zu7Kinematics.from_config(cfg)
        self.torch_g = BentTorchSensorModel(cfg, self.kin)
        self.com_eval = WholeBodyCoM(cfg, self.torch_g.payload_mass_kg, self.torch_g.payload_centroid_m)
        self.arm_xyz = np.asarray(cfg['robot']['dog_to_arm_xyz_m'], dtype=np.float64)
        self.arm_rpy = np.asarray(cfg['robot']['dog_to_arm_rpy_rad'], dtype=np.float64)
        self.base_off = np.asarray(cfg['arm_model']['kinematics'].get('base_offset_m', [0.0, 0.0, 0.0]), dtype=np.float64)
        self.home_q = np.radians(np.asarray(cfg['robot']['home_q_deg'], dtype=np.float64))
        self.T_mount = make_T(rpy_to_rot(*self.arm_rpy), self.arm_xyz) @ make_T(np.eye(3), self.base_off)
        self.standoff_m = float(plan.metadata.planning_params.get('scan_standoff_m', 0.185))
        self.dog_safe_r = float(cfg['collision']['dog_safe_radius_m'])

        # 提取当前方案内全部工件与车间障碍的 2D AABB（用于外撤/衔接位）
        self.obs_boxes: List[Tuple[float, float, float, float]] = []
        for wid, wsum in plan.workpieces.items():
            ox, oy = wsum.T_map_workpiece.xyz_m[0], wsum.T_map_workpiece.xyz_m[1]
            self.obs_boxes.append((
                ox + wsum.bbox_min_wp_m[0], ox + wsum.bbox_max_wp_m[0],
                oy + wsum.bbox_min_wp_m[1], oy + wsum.bbox_max_wp_m[1],
            ))
        self.obs_boxes.extend(extract_env_boxes_2d(cfg))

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

        # 1. 移动到扫描准备位 ready_pose
        from_home = float(np.linalg.norm(q_cur - self.home_q)) < 0.05
        n_ap = 18 if from_home else 12
        for k in range(1, n_ap + 1):
            s = k / float(n_ap)
            q_k = self._safe_interp_arm(q_cur, q_ready, s, unfold=True) if from_home else (q_cur + (q_ready - q_cur) * smoothstep(s))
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
            sen_d = wp.sensor_pose_wp.model_dump(mode='json')
            tcp_d = wp.tcp_pose_wp.model_dump(mode='json')
            if wi == 0 or sub_steps == 1:
                _push('FINE_SCAN', f'IL-PF170 连续扫描 #{task.weld_order} {task.seam_id} ({wi + 1}/{len(wps)})',
                      q_wp, True, wp.fcl_clearance_mm, swept, sen_d, tcp_d)
            else:
                q_prev = np.asarray(wps[wi - 1].q_rad, dtype=np.float64)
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
            for k in range(1, 16):
                q_k = self._safe_interp_arm(q_retreat, self.home_q, k / 15.0, unfold=False)
                _push('ARM_HOME', '机械臂折叠归位', q_k, False, st.min_fcl_clearance_mm, swept)
            return self.home_q.copy()

        return q_retreat

    def build_full_mission_frames(self) -> List[FrameState]:
        """构建完整多站流程回放帧序列（站间 A* 避障 → 站姿切换 → 逐缝扫描 → 归位）。"""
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

            # 4. 逐条执行该站负责的全部精配准扫描任务（严格按工艺顺序）
            st_dog6, st_legs, st_poly = make_stance_state(dst_pose, dst_mode)
            q_cur = self.home_q.copy()
            for ti, task in enumerate(st.scan_tasks):
                is_last = (ti == len(st.scan_tasks) - 1)
                q_cur = self._append_task_frames(
                    frames, st, task, st_dog6, st_legs, st_poly, q_cur,
                    completed_seams, include_return_home=is_last,
                )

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
        """构建选中单条焊缝的独立精配准扫描预览帧序列（直接定位至对应站位与最佳站姿）。"""
        frames: List[FrameState] = []
        completed: List[str] = []
        for st in self.plan.weld_stations:
            matched = [t for t in st.scan_tasks if t.seam_id == seam_id]
            if not matched:
                continue
            pose = np.asarray(st.dog_pose_map_xyyaw, dtype=np.float64)
            st_dog6, st_legs, st_poly = make_stance_state(pose, st.stance.value)
            q_cur = self.home_q.copy()
            # 停顿几帧便于甲方看清所选站位与站姿
            for _ in range(5):
                frames.append(FrameState(
                    frame_idx=len(frames), t_sec=round(len(frames) * DT_FRAME, 3),
                    phase='STATION_READY', phase_zh=f'单缝预览 · 站位 {st.station_id} [{st.stance_zh}]',
                    station_id=st.station_id, stance=st.stance.value,
                    task_id=matched[0].task_id, seam_id=seam_id, weld_order=matched[0].weld_order,
                    dog6=st_dog6.copy(), legs=dict(st_legs), q_arm=self.home_q.copy(),
                    poly_half_xy=st_poly, laser_on=False, scan_standoff_m=self.standoff_m,
                    fcl_clearance_mm=st.min_fcl_clearance_mm, scanned_pts_map=[],
                    completed_seam_ids=list(completed),
                    weld_reach_summary=matched[0].weld_reachability.model_dump(mode='json'),
                ))
            for ti, task in enumerate(matched):
                q_cur = self._append_task_frames(
                    frames, st, task, st_dog6, st_legs, st_poly, q_cur,
                    completed, include_return_home=(ti == len(matched) - 1),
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
        phase_type = 'work' if frame.phase in ('READY_APPROACH', 'SCAN_DESCEND', 'FINE_SCAN', 'SCAN_RETREAT') else 'static'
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
