"""
================================================================================
文件：core/torch_sensor.py
用途：35° 内弯鹅颈外置气冷自动焊枪（9 部件）+ 英莱 IL-PF170 线激光精配准传感器
      刚体几何外参模型，支持：
        1. 焊接 TCP 坐标系（T_6_tcp，干伸长 wire_stickout_m）与 6-DoF IK 反算；
        2. 精配准激光焦点坐标系（T_6_scan_focus(standoff_m)）：将激光线中心直接对准
           目标焊缝点，按可配置扫描工作距（默认 0.185 m，落在 IL-PF170 景深 0.127~0.253 m）
           保持紫铜喷嘴在粗配准误差下具备充分避碰净空，并精确反算 6-DoF 扫描关节角；
        3. 合负载质量与质心计算（供 84.6 kg 整机 3D 质心稳定模型使用）。
================================================================================
"""
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .kinematics_zu7 import Zu7Kinematics
from .transforms import inv_T, make_T, rot_to_rpy, rot_y


class BentTorchSensorModel:
    """由 hardware_q2b_zu7.yaml 驱动的弯颈焊枪 + IL-PF170 线激光刚体变换模型。"""

    def __init__(self, cfg: Dict[str, Any], kin: Zu7Kinematics):
        self.cfg = cfg
        self.kin = kin
        tc = cfg['torch']
        sc = cfg['laser_sensor']
        ps = cfg['precision_scan']

        # 焊枪 9 部件几何参数（m / rad）
        self.flange_thick = float(tc['flange_thick_m'])
        self.flange_r = float(tc['flange_radius_m'])
        self.off_x = float(tc['bracket_offset_x_m'])
        self.brk_z = float(tc['bracket_fwd_z_m'])
        self.brk_r = float(tc['bracket_radius_m'])
        self.clutch_len = float(tc['clutch_len_m'])
        self.clutch_front_z = float(tc['clutch_front_z_m'])
        self.clutch_r = float(tc['clutch_radius_m'])
        self.cable_p0 = np.asarray(tc['cable_origin_xyz_m'], dtype=np.float64)
        self.cable_p1 = np.asarray(tc['cable_end_xyz_m'], dtype=np.float64)
        self.cable_r = float(tc['cable_radius_m'])
        self.bend_rad = math.radians(float(tc['bend_deg']))
        self.root_l = float(tc['neck_root_len_m'])
        self.arc_r = float(tc['neck_arc_radius_m'])
        self.exit_l = float(tc['neck_exit_len_m'])
        self.neck_r = float(tc['neck_radius_m'])
        self.ins_l = float(tc['insulator_len_m'])
        self.noz_l = float(tc['nozzle_len_m'])
        self.stick_l = float(tc['wire_stickout_m'])
        self.noz_r = float(tc['nozzle_radius_m'])
        self.tip_exempt = float(tc['tip_exempt_len_m'])
        self.noz_total = self.exit_l + self.ins_l + self.noz_l + self.stick_l

        # IL-PF170 线激光外参
        self.sensor_enabled = bool(sc.get('enabled', True))
        self.sensor_box = np.asarray(sc['box_size_m'], dtype=np.float64)
        self.la = float(sc['lookahead_m'])
        self.sd = float(sc['standoff_m'])
        self.alpha = math.radians(float(sc['tilt_deg']))
        self.fov_half = math.radians(float(sc['fov_half_deg']))
        self.range_min_m = float(sc['range_min_m'])
        self.range_max_m = float(sc['range_max_m'])
        self.bracket_r = float(sc['bracket_radius_m'])
        # 阶段二：点云采集配准相机 3D 视锥参数（水平/垂直视场角与有效测距，缺省值平滑兼容旧配置）
        self.capture_fov_h_deg = float(sc.get('capture_fov_h_deg', 62.0))
        self.capture_fov_v_deg = float(sc.get('capture_fov_v_deg', 46.0))
        self.capture_fov_h_rad = math.radians(self.capture_fov_h_deg)
        self.capture_fov_v_rad = math.radians(self.capture_fov_v_deg)
        self.capture_working_dist_m = float(sc.get('capture_working_dist_m', 0.460))
        self.capture_range_min_m = float(sc.get('capture_range_min_m', 0.220))
        self.capture_range_max_m = float(sc.get('capture_range_max_m', 0.800))

        # 精配准 FOV 约束开关（来自 process_and_scan.yaml）
        self.fov_hard_constraint = bool(ps.get('fov_hard_constraint', True))
        self.fov_max_blocked_rays = int(ps.get('fov_max_blocked_rays', 0))
        self.fov_sample_rays = int(ps.get('fov_sample_rays', 3))

        # 关键刚体变换链（全部在 Link_6 法兰坐标系下）
        self.T_6_clutch = make_T(np.eye(3), [self.off_x, 0.0, self.clutch_front_z])
        dx_arc = -self.arc_r * (1.0 - math.cos(self.bend_rad))
        dz_arc = self.root_l + self.arc_r * math.sin(self.bend_rad)
        self.T_clutch_noz = make_T(rot_y(-self.bend_rad), [dx_arc, 0.0, dz_arc])
        self.T_6_noz = self.T_6_clutch @ self.T_clutch_noz
        self.T_noz_tcp = make_T(np.eye(3), [0.0, 0.0, self.noz_total])
        self.T_6_tcp = self.T_6_noz @ self.T_noz_tcp
        self.T_tcp_6 = inv_T(self.T_6_tcp)

        # 鹅颈 35° 圆弧中点（用于 2 段圆弧 FCL 胶囊拟合）
        half_th = 0.5 * self.bend_rad
        self.arc_mid_in_clutch = np.array([
            -self.arc_r * (1.0 - math.cos(half_th)),
            0.0,
            self.root_l + self.arc_r * math.sin(half_th),
        ], dtype=np.float64)
        self.arc_end_in_clutch = np.array([dx_arc, 0.0, dz_arc], dtype=np.float64)

        # IL-PF170 发射窗坐标系（光轴 +Z_sensor 在距离 sd=170mm 处精准命中 TCP 前方 +30mm）
        sx = self.la + self.sd * math.sin(self.alpha)
        sz = self.noz_total - self.sd * math.cos(self.alpha)
        self.T_noz_sensor = make_T(rot_y(-self.alpha), [sx, 0.0, sz])
        self.T_6_sensor = self.T_6_noz @ self.T_noz_sensor
        self.T_sensor_6 = inv_T(self.T_6_sensor)
        self.T_6_sensor_box = self.T_6_sensor @ make_T(np.eye(3), [0.0, 0.0, -0.5 * self.sensor_box[2]])
        self.T_tcp_sensor = self.T_tcp_6 @ self.T_6_sensor

        # 末端合负载与合质心（用于整机 3D CoM 计算）
        m_t = float(tc['mass_kg'])
        c_t = np.asarray(tc['centroid_in_flange_mm'], dtype=np.float64)
        if self.sensor_enabled:
            m_s = float(sc['mass_kg'])
            c_s = np.asarray(sc['centroid_in_flange_mm'], dtype=np.float64)
            self.payload_mass_kg = round(m_t + m_s, 3)
            self.payload_centroid_mm = [round(float(v), 2) for v in ((m_t * c_t + m_s * c_s) / (m_t + m_s))]
        else:
            self.payload_mass_kg = round(m_t, 3)
            self.payload_centroid_mm = [round(float(v), 2) for v in c_t]
        self.payload_centroid_m = np.asarray(self.payload_centroid_mm, dtype=np.float64) * 1e-3

        # 名义 TCP 偏置模长（规划粗筛半径）
        self.tcp_offset_norm_m = float(np.linalg.norm(self.T_6_tcp[:3, 3]))
        rpy_tcp = rot_to_rpy(self.T_6_tcp[:3, :3])
        self.jaka_tool_tcp_mm_rad = [
            round(float(self.T_6_tcp[0, 3]) * 1000.0, 3),
            round(float(self.T_6_tcp[1, 3]) * 1000.0, 3),
            round(float(self.T_6_tcp[2, 3]) * 1000.0, 3),
            round(float(rpy_tcp[0]), 5),
            round(float(rpy_tcp[1]), 5),
            round(float(rpy_tcp[2]), 5),
        ]

    def T_6_scan_focus(self, standoff_m: float) -> np.ndarray:
        """构造 Link_6 -> 激光扫描焦点系变换。

        当 standoff_m == 0.170 m 时，焦点位于焊接 TCP 前方 +30 mm（与焊缝同平面）；
        当 standoff_m == 0.185 m 时，激光线仍精准命中焊缝目标点，而紫铜喷嘴自动抬离
        工件约 24.5 mm（10 mm 干伸长 + 14.5 mm 额外净空），避免粗配准误差导致扫缝碰撞。
        """
        d = float(standoff_m)
        dd = d - self.sd
        px = self.la - dd * math.sin(self.alpha)
        pz = self.noz_total + dd * math.cos(self.alpha)
        return self.T_6_noz @ make_T(np.eye(3), [px, 0.0, pz])

    def T_scan_focus_sensor(self, standoff_m: float) -> np.ndarray:
        """扫描焦点系 -> IL-PF170 发射窗系的刚体变换（用于与站位无关的 FOV 预计算）。"""
        return inv_T(self.T_6_scan_focus(standoff_m)) @ self.T_6_sensor

    def solve_ik_for_tcp(
        self,
        T_0_tcp: np.ndarray,
        q_ref: Optional[Sequence[float]] = None,
    ) -> List[Tuple[np.ndarray, int]]:
        """给定 Link_0 下目标焊接 TCP 位姿，求解 Zu7 全部 8 分支关节角。"""
        T_0_link6 = T_0_tcp @ self.T_tcp_6
        return self.kin.analytical_ik_6dof_flange(T_0_link6, q_ref=q_ref)

    def solve_ik_for_scan_focus(
        self,
        T_0_focus: np.ndarray,
        standoff_m: float,
        q_ref: Optional[Sequence[float]] = None,
    ) -> List[Tuple[np.ndarray, int]]:
        """给定 Link_0 下目标精配准激光焦点位姿与工作距，求解 Zu7 全部 8 分支关节角。"""
        T_focus_6 = inv_T(self.T_6_scan_focus(standoff_m))
        T_0_link6 = T_0_focus @ T_focus_6
        return self.kin.analytical_ik_6dof_flange(T_0_link6, q_ref=q_ref)

    def solve_ik_for_sensor_pose(
        self,
        T_0_sensor: np.ndarray,
        q_ref: Optional[Sequence[float]] = None,
    ) -> List[Tuple[np.ndarray, int]]:
        """给定 Link_0 下目标相机发射窗/光心位姿 T_0_sensor，求解 Zu7 全部 8 分支关节角。"""
        T_0_link6 = T_0_sensor @ self.T_sensor_6
        return self.kin.analytical_ik_6dof_flange(T_0_link6, q_ref=q_ref)
