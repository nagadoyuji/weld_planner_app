"""
================================================================================
文件：core/q2b_posture.py
用途：Q2B 四激光版（天狼 Q25 Ultra 真实 13 连杆 CAD）五档站姿定义、四足解析逆解、
      13 连杆 3D 渲染变换与 84.6 kg 整机 3D 质心 / 支撑多边形抗倾覆稳定评估。
说明：
  - 完全独立于 ROS 2，纯 NumPy 实现；
  - 五档站姿与腿部几何参数严格对齐 assets/meshes/q2b/q2b_kinematics_inertia.json；
  - 四足解析逆解全站姿足底贴地误差 0.00 mm。
================================================================================
"""
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .transforms import inv_T, make_T, rot_x, rot_y, rot_z, rpy_to_rot

# Q2B 四激光版实测腿部几何参数（m）
HIP_X = 0.2910
HIP_Y = 0.1300
L_ABAD = 0.0718
L_THIGH = 0.3034
L_CALF = 0.3245
FOOT_R = 0.0320
L_CALF_EFF = L_CALF + FOOT_R  # 膝关节到足底触地面的有效长度 0.3565 m

LEG_PREFIXES = (
    ('FL', 1.0, 1.0),
    ('FR', 1.0, -1.0),
    ('RL', -1.0, 1.0),
    ('RR', -1.0, -1.0),
)

LEG_JOINT_NAMES = tuple(
    f'{pref}_{part}_joint'
    for pref, _, _ in LEG_PREFIXES
    for part in ('hip', 'thigh', 'calf')
)

# 五档机器狗站姿参数表（与 Q25 Ultra / Q2B 实机模型完全对齐）
STANCE_MODES: Dict[str, Dict[str, Any]] = {
    'stand': {
        'label': 'STAND',
        'zh': '常规站立',
        'z': 0.5086, 'pitch': 0.0, 'roll': 0.0,
        'foot_x': 0.2910, 'foot_y': 0.2018,
        'poly_x': 0.2910, 'poly_y': 0.2018,
        'ob_hl': 0.475, 'ob_hw': 0.235,
    },
    'lean_fwd': {
        'label': 'LEAN_FWD',
        'zh': '站立前倾',
        'z': 0.490, 'pitch': math.radians(10.0), 'roll': 0.0,
        'foot_x': 0.310, 'foot_y': 0.205,
        'poly_x': 0.310, 'poly_y': 0.205,
        'ob_hl': 0.475, 'ob_hw': 0.235,
    },
    'crouch': {
        'label': 'CROUCH',
        'zh': '匍匐低蹲',
        'z': 0.365, 'pitch': 0.0, 'roll': 0.0,
        'foot_x': 0.335, 'foot_y': 0.215,
        'poly_x': 0.335, 'poly_y': 0.215,
        'ob_hl': 0.475, 'ob_hw': 0.240,
    },
    'crouch_lean': {
        'label': 'CROUCH_LEAN',
        'zh': '低蹲前倾',
        'z': 0.355, 'pitch': math.radians(9.0), 'roll': 0.0,
        'foot_x': 0.340, 'foot_y': 0.215,
        'poly_x': 0.340, 'poly_y': 0.215,
        'ob_hl': 0.475, 'ob_hw': 0.240,
    },
    'kneel': {
        'label': 'KNEEL',
        'zh': '跪伏低重心',
        'z': 0.200, 'pitch': math.radians(4.0), 'roll': 0.0,
        'foot_x': 0.365, 'foot_y': 0.220,
        # 跪伏时腹部防护垫、膝关节与足底共同触地，支撑多边形显著扩大
        'poly_x': 0.460, 'poly_y': 0.235,
        'ob_hl': 0.485, 'ob_hw': 0.245,
    },
}

DEFAULT_STANCE_ORDER = ('stand', 'lean_fwd', 'crouch', 'crouch_lean', 'kneel')

# Q2B 13 连杆真实质量（kg）与局部质心（m）：机身 36.5 + 四腿 4 × 6.0 = 60.5 kg
DOG_BODY_MASS = 36.5
DOG_BODY_COM_LOCAL = np.array([-0.0067, 0.0024, 0.0012], dtype=np.float64)
LEG_LINK_MASSES = {
    'hip': (1.8, np.array([-0.0038, 0.0418, -0.0059], dtype=np.float64)),
    'thigh': (2.8, np.array([-0.0176, 0.0, -0.0873], dtype=np.float64)),
    'calf': (1.4, np.array([0.0131, 0.0, -0.2137], dtype=np.float64)),
}


def solve_q2b_legs(z: float, pitch: float, roll: float, foot_x: float = 0.315, foot_y: float = 0.205) -> Dict[str, float]:
    """四足解析逆解：给定机身高度 z、俯仰 pitch、横滚 roll 与落足半跨，反解 12 路腿关节角。

    几何特性：
      - 保持四只足底精准贴合地面 z = 0；
      - 严格匹配 Q2B 真实 CAD 全后肘构型（q_calf < 0）。
    """
    R_pr = rot_y(pitch) @ rot_x(roll)
    R_inv = R_pr.T
    p_base = np.array([0.0, 0.0, float(z)], dtype=np.float64)
    joints: Dict[str, float] = {}

    for prefix, sx, sy in LEG_PREFIXES:
        p_foot_g = np.array([sx * foot_x, sy * foot_y, 0.0], dtype=np.float64)
        p_foot_b = R_inv @ (p_foot_g - p_base)
        p_hip_b = np.array([sx * HIP_X, sy * HIP_Y, 0.0], dtype=np.float64)
        rx, ry, rz = p_foot_b - p_hip_b

        d_yz2 = float(ry * ry + rz * rz)
        h_leg = math.sqrt(max(d_yz2 - L_ABAD * L_ABAD, 0.0025))
        q_hip = math.atan2(float(ry), -float(rz)) - math.atan2(sy * L_ABAD, h_leg)
        q_hip = max(-0.60, min(0.60, q_hip))

        dist2 = float(rx * rx + h_leg * h_leg)
        max_r = (L_THIGH + L_CALF_EFF) * 0.995
        min_r = abs(L_CALF_EFF - L_THIGH) + 0.02
        raw_d = math.sqrt(dist2)
        dist = max(min_r, min(max_r, raw_d))
        scale = dist / max(raw_d, 1e-6)
        rx_c, h_c = float(rx) * scale, h_leg * scale

        cos_k = (rx_c * rx_c + h_c * h_c - L_THIGH * L_THIGH - L_CALF_EFF * L_CALF_EFF) / (2.0 * L_THIGH * L_CALF_EFF)
        cos_k = max(-0.999, min(0.999, cos_k))
        q_calf = -math.acos(cos_k)
        phi = math.atan2(-rx_c, h_c)
        psi = math.atan2(L_CALF_EFF * math.sin(q_calf), L_THIGH + L_CALF_EFF * math.cos(q_calf))
        q_th = phi - psi

        joints[f'{prefix}_hip_joint'] = float(q_hip)
        joints[f'{prefix}_thigh_joint'] = float(q_th)
        joints[f'{prefix}_calf_joint'] = float(q_calf)

    return joints


def make_stance_state(pose_xyyaw: Sequence[float], mode_name: str) -> Tuple[np.ndarray, Dict[str, float], Tuple[float, float]]:
    """根据平面位姿 (x, y, yaw) 与站姿名称生成 (dog6, legs_12, poly_half_xy)。"""
    sp = STANCE_MODES[mode_name]
    dog6 = np.array([float(pose_xyyaw[0]), float(pose_xyyaw[1]), sp['z'], float(pose_xyyaw[2]), sp['pitch'], sp['roll']], dtype=np.float64)
    legs = solve_q2b_legs(sp['z'], sp['pitch'], sp['roll'], sp['foot_x'], sp['foot_y'])
    return dog6, legs, (float(sp['poly_x']), float(sp['poly_y']))


def interpolate_stance_pose(
    pose_a: Sequence[float],
    mode_a: str,
    pose_b: Sequence[float],
    mode_b: str,
    s: float,
) -> Tuple[np.ndarray, Dict[str, float], Tuple[float, float]]:
    """在两个 (x, y, yaw) + 站姿档之间平滑插值，并实时反解 12 路腿关节保持四足贴地。"""
    sa, sb = STANCE_MODES[mode_a], STANCE_MODES[mode_b]
    x = float(pose_a[0]) + (float(pose_b[0]) - float(pose_a[0])) * s
    y = float(pose_a[1]) + (float(pose_b[1]) - float(pose_a[1])) * s
    dyaw = (float(pose_b[2]) - float(pose_a[2]) + math.pi) % (2.0 * math.pi) - math.pi
    yaw = (float(pose_a[2]) + dyaw * s + math.pi) % (2.0 * math.pi) - math.pi
    z = sa['z'] + (sb['z'] - sa['z']) * s
    pitch = sa['pitch'] + (sb['pitch'] - sa['pitch']) * s
    roll = sa['roll'] + (sb['roll'] - sa['roll']) * s
    fx = sa['foot_x'] + (sb['foot_x'] - sa['foot_x']) * s
    fy = sa['foot_y'] + (sb['foot_y'] - sa['foot_y']) * s
    px = sa['poly_x'] + (sb['poly_x'] - sa['poly_x']) * s
    py = sa['poly_y'] + (sb['poly_y'] - sa['poly_y']) * s
    legs = solve_q2b_legs(z, pitch, roll, fx, fy)
    dog6 = np.array([x, y, z, yaw, pitch, roll], dtype=np.float64)
    return dog6, legs, (float(px), float(py))


def compute_q2b_link_transforms(dog6: Sequence[float], legs: Dict[str, float]) -> Dict[str, np.ndarray]:
    """计算 Q2B 全部 13 个连杆在 map 坐标系下的 4x4 变换矩阵（供 3D 渲染与足底验证）。"""
    x, y, z, yaw, pitch, roll = [float(v) for v in dog6]
    T_base = make_T(rpy_to_rot(roll, pitch, yaw), [x, y, z])
    tfs: Dict[str, np.ndarray] = {'body': T_base}
    for pref, sx, sy in LEG_PREFIXES:
        Th = T_base @ make_T(rot_x(legs[f'{pref}_hip_joint']), [sx * HIP_X, sy * HIP_Y, 0.0])
        Tt = Th @ make_T(rot_y(legs[f'{pref}_thigh_joint']), [0.0, sy * L_ABAD, 0.0])
        Tc = Tt @ make_T(rot_y(legs[f'{pref}_calf_joint']), [0.0, 0.0, -L_THIGH])
        tfs[f'{pref}_hip'] = Th
        tfs[f'{pref}_thigh'] = Tt
        tfs[f'{pref}_calf'] = Tc
    return tfs


def compute_foot_contact_errors(mode_name: str) -> Dict[str, float]:
    """校验指定站姿下四只足底最低点相对地面 z = 0 的接触误差（m）。"""
    dog6, legs, _ = make_stance_state((0.0, 0.0, 0.0), mode_name)
    tfs = compute_q2b_link_transforms(dog6, legs)
    errs: Dict[str, float] = {}
    for pref, _, _ in LEG_PREFIXES:
        Tc = tfs[f'{pref}_calf']
        p_foot = Tc[:3, :3] @ np.array([0.0, 0.0, -L_CALF_EFF], dtype=np.float64) + Tc[:3, 3]
        errs[pref] = abs(float(p_foot[2]))
    return errs


def support_polygon_world(pose_xyyaw: Sequence[float], poly_half_xy: Sequence[float]) -> List[Tuple[float, float]]:
    """返回地面支撑多边形 4 个角点（map 系逆时针顺序，供 Qt 3D 绘制）。"""
    x, y, yaw = float(pose_xyyaw[0]), float(pose_xyyaw[1]), float(pose_xyyaw[2])
    px, py = float(poly_half_xy[0]), float(poly_half_xy[1])
    c, s = math.cos(yaw), math.sin(yaw)
    return [
        (x + sx * px * c - sy * py * s, y + sx * px * s + sy * py * c)
        for sx, sy in ((1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0))
    ]


def make_station_transforms(
    pose_xyyaw: Sequence[float],
    mode_name: str,
    arm_mount_xyz: Sequence[float],
    arm_mount_rpy: Sequence[float],
    base_offset_m: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, float], Tuple[float, float]]:
    """一次计算单站位所需全部基座变换矩阵 (T_base, T_link0, T_l0_inv, T_base_inv, dog6, legs, poly)。"""
    dog6, legs, poly = make_stance_state(pose_xyyaw, mode_name)
    x, y, z, yaw, pitch, roll = [float(v) for v in dog6]
    T_base = make_T(rpy_to_rot(roll, pitch, yaw), [x, y, z])
    T_mount = make_T(rpy_to_rot(arm_mount_rpy[0], arm_mount_rpy[1], arm_mount_rpy[2]), arm_mount_xyz)
    T_link0 = T_base @ T_mount @ make_T(np.eye(3), base_offset_m)
    return T_base, T_link0, inv_T(T_link0), inv_T(T_base), dog6, legs, poly


def exact_dog_mass_moment(T_base: np.ndarray, legs: Dict[str, float]) -> Tuple[float, np.ndarray]:
    """精确累加 Q2B 机身（36.5 kg）+ 12 路腿连杆（24.0 kg）= 60.5 kg 的质量与一阶质量矩。"""
    m_acc = float(DOG_BODY_MASS)
    p_acc = m_acc * (T_base[:3, :3] @ DOG_BODY_COM_LOCAL + T_base[:3, 3])
    for pref, sx, sy in LEG_PREFIXES:
        Th = T_base @ make_T(rot_x(legs[f'{pref}_hip_joint']), [sx * HIP_X, sy * HIP_Y, 0.0])
        Tt = Th @ make_T(rot_y(legs[f'{pref}_thigh_joint']), [0.0, sy * L_ABAD, 0.0])
        Tc = Tt @ make_T(rot_y(legs[f'{pref}_calf_joint']), [0.0, 0.0, -L_THIGH])
        for part, Tl in (('hip', Th), ('thigh', Tt), ('calf', Tc)):
            lm, c_loc = LEG_LINK_MASSES[part]
            c_adj = c_loc.copy()
            if part == 'hip':
                c_adj[1] *= sy
            m_acc += float(lm)
            p_acc = p_acc + float(lm) * (Tl[:3, :3] @ c_adj + Tl[:3, 3])
    return m_acc, p_acc


class WholeBodyCoM:
    """84.6 kg 整机 3D 质心、支撑多边形裕度与抗倾覆稳定角评估器。"""

    def __init__(
        self,
        cfg: Dict[str, Any],
        payload_mass_kg: Optional[float] = None,
        payload_centroid_m: Optional[Sequence[float]] = None,
    ):
        self.cfg = cfg
        self.arm_masses = cfg['_arm_link_masses_norm']
        sc = cfg['stability']
        self.work_min_margin = float(sc['weld_scan_min_margin_m'])
        self.work_min_tip = float(sc['weld_scan_min_tip_angle_deg'])
        self.static_min_margin = float(sc['static_min_margin_m'])
        self.static_min_tip = float(sc['static_min_tip_angle_deg'])
        self.warn_margin = float(sc['hud_warn_margin_m'])
        self.warn_tip = float(sc['hud_warn_tip_angle_deg'])

        if payload_mass_kg is None or payload_centroid_m is None:
            tc = cfg['torch']
            lc = cfg['laser_sensor']
            mt = float(tc['mass_kg'])
            ct = np.asarray(tc['centroid_in_flange_mm'], dtype=np.float64) * 1e-3
            if lc.get('enabled', True):
                ms = float(lc['mass_kg'])
                cs = np.asarray(lc['centroid_in_flange_mm'], dtype=np.float64) * 1e-3
                self.payload_mass = mt + ms
                self.payload_com = (mt * ct + ms * cs) / self.payload_mass
            else:
                self.payload_mass = mt
                self.payload_com = ct
        else:
            self.payload_mass = float(payload_mass_kg)
            self.payload_com = np.asarray(payload_centroid_m, dtype=np.float64)

        self.extra_mass = float(cfg['robot'].get('extra_backpack_mass_kg', 0.0))
        self.extra_com_base = np.asarray(
            cfg['robot'].get('extra_backpack_com_base_m', [-0.18, 0.0, 0.16]),
            dtype=np.float64,
        )
        self.total_mass_kg = (
            float(cfg['robot']['dog_mass_kg'])
            + sum(m for m, _ in self.arm_masses.values())
            + self.payload_mass
            + self.extra_mass
        )

    def precompute_dog(self, T_base: np.ndarray, legs: Dict[str, float]) -> Tuple[float, np.ndarray]:
        """预计算单站静止时机器狗（+可选背包）质量矩，加速内层循环。"""
        dm, dp = exact_dog_mass_moment(T_base, legs)
        if self.extra_mass > 1e-9:
            dm += self.extra_mass
            dp = dp + self.extra_mass * (T_base[:3, :3] @ self.extra_com_base + T_base[:3, 3])
        return dm, dp

    def compute_com(
        self,
        dog_m: float,
        dog_mp: np.ndarray,
        T_link0: np.ndarray,
        links: Dict[str, np.ndarray],
    ) -> np.ndarray:
        """结合预计算的狗质量矩与机械臂 FK 连杆位姿，返回整机 3D 质心 [x, y, z] (m)。"""
        R0, t0 = T_link0[:3, :3], T_link0[:3, 3]
        tot_m = dog_m
        tot_mp = dog_mp.copy()
        for lname, (lm, c_loc) in self.arm_masses.items():
            Tl = links[lname]
            p_l = R0 @ (Tl[:3, :3] @ c_loc + Tl[:3, 3]) + t0
            tot_m += lm
            tot_mp = tot_mp + lm * p_l
        T6 = T_link0 @ links['Link_6']
        p_tool = T6[:3, :3] @ self.payload_com + T6[:3, 3]
        tot_m += self.payload_mass
        tot_mp = tot_mp + self.payload_mass * p_tool
        return tot_mp / tot_m

    def evaluate(
        self,
        com_world: Sequence[float],
        dog_xyyaw: Sequence[float],
        poly_half_xy: Sequence[float],
        phase: str = 'work',
    ) -> Dict[str, Any]:
        """计算整机质心抗倾覆稳定角、支撑裕度、最近边点与三色状态。"""
        x, y, yaw = float(dog_xyyaw[0]), float(dog_xyyaw[1]), float(dog_xyyaw[2])
        px, py = float(poly_half_xy[0]), float(poly_half_xy[1])
        dx, dy = float(com_world[0]) - x, float(com_world[1]) - y
        c, s = math.cos(yaw), math.sin(yaw)
        lx = c * dx + s * dy
        ly = -s * dx + c * dy

        rem_x_pos, rem_x_neg = px - lx, px + lx
        rem_y_pos, rem_y_neg = py - ly, py + ly
        d_margin = min(rem_x_pos, rem_x_neg, rem_y_pos, rem_y_neg)

        if d_margin < 0.0:
            nx_l = max(-px, min(px, lx))
            ny_l = max(-py, min(py, ly))
        else:
            if d_margin == rem_x_pos:
                nx_l, ny_l = px, ly
            elif d_margin == rem_x_neg:
                nx_l, ny_l = -px, ly
            elif d_margin == rem_y_pos:
                nx_l, ny_l = lx, py
            else:
                nx_l, ny_l = lx, -py
        nx_w = x + c * nx_l - s * ny_l
        ny_w = y + s * nx_l + c * ny_l

        z_c = max(float(com_world[2]), 0.05)
        tip_deg = math.degrees(math.atan2(d_margin, z_c))

        min_m = self.work_min_margin if phase == 'work' else self.static_min_margin
        min_t = self.work_min_tip if phase == 'work' else self.static_min_tip
        ok = (d_margin >= min_m - 1e-9) and (tip_deg >= min_t - 1e-9)

        if not ok:
            status = 'UNSTABLE'
        elif d_margin >= self.warn_margin and tip_deg >= self.warn_tip:
            status = 'STABLE'
        else:
            status = 'WARN'

        return {
            'ok': bool(ok),
            'status': status,
            'd_margin_m': float(d_margin),
            'tip_angle_deg': float(tip_deg),
            'com_z_m': float(z_c),
            'com_world_m': [float(com_world[0]), float(com_world[1]), float(com_world[2])],
            'nearest_edge_pt_map': [float(nx_w), float(ny_w), 0.015],
        }
