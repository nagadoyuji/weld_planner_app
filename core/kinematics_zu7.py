"""
================================================================================
文件：core/kinematics_zu7.py
用途：JAKA Zu7 六轴协作机械臂参数化运动学求解器（严格对齐 assets/urdf/jaka_zu7.urdf）：
  - fk_links(q)：Link_0 ~ Link_6 精确 4x4 齐次位姿字典；
  - linear_jacobian_sv_min(q)：法兰线速度几何雅可比最小奇异值 σ_min（奇异点防线）；
  - analytical_ik_6dof_flange(T_0_link6, q_ref)：精确 8 分支 6-DoF 解析逆解；
  - within_hard_limits(q) / min_limit_margin_deg(q)：关节软硬限位校验；
  - verify_fk_against_urdf(urdf_path)：直接解析 URDF XML 进行随机位姿 FK 误差核验。
================================================================================
"""
import math
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .transforms import make_T, rot_x, rot_z, unit, xyzrpy_to_T

# 机械臂 6 个关节标准名称（对齐 jaka_zu7.urdf）
ARM_JOINT_NAMES = ('joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5', 'joint_6')

_RX_P90 = rot_x(math.pi / 2.0)
_RX_N90 = rot_x(-math.pi / 2.0)


def _fit_joint(val: float, lo: float, hi: float, ref: Optional[float] = None) -> Optional[float]:
    """在 2*pi 等价周期中为关节角 val 寻找落入 [lo, hi] 且最贴近 ref 的解。"""
    cands = []
    for k in (-2, -1, 0, 1, 2):
        v = float(val) + k * 2.0 * math.pi
        if lo + 1e-5 <= v <= hi - 1e-5:
            cands.append(v)
    if not cands:
        return None
    if ref is None:
        return min(cands, key=lambda x: abs(x))
    return min(cands, key=lambda x: abs(x - float(ref)))


class Zu7Kinematics:
    """参数化 JAKA Zu 系列（UR 构型）运动学与 8 分支解析逆解器。

    URDF 关节链（Link_0 -> Link_6）：
      - joint_1: xyz=(0, 0, D1),       rpy=(0, 0, 0),       axis=+Z
      - joint_2: xyz=(0, 0, 0),        rpy=(+pi/2, 0, 0),   axis=+Z
      - joint_3: xyz=(A2, 0, 0),       rpy=(0, 0, 0),       axis=+Z
      - joint_4: xyz=(A3, 0, -D4),     rpy=(0, 0, 0),       axis=+Z
      - joint_5: xyz=(0, -D5, 0),      rpy=(+pi/2, 0, 0),   axis=+Z
      - joint_6: xyz=(0, +D6, 0),      rpy=(-pi/2, 0, 0),   axis=+Z
    """

    def __init__(
        self,
        kin_cfg: Dict[str, Any],
        joint_limits_deg: Sequence[Sequence[float]],
        limit_margin_deg: float = 5.0,
        min_sing: float = 0.04,
    ):
        self.base_offset = np.asarray(kin_cfg.get('base_offset_m', [0.0, 0.0, 0.0]), dtype=np.float64)
        self.D1 = float(kin_cfg['D1'])
        self.A2 = float(kin_cfg['A2'])
        self.A3 = float(kin_cfg['A3'])
        self.D4 = float(kin_cfg['D4'])
        self.D5 = float(kin_cfg['D5'])
        self.D6 = float(kin_cfg['D6'])
        self.min_sing = float(min_sing)

        lims = np.radians(np.asarray(joint_limits_deg, dtype=np.float64))
        mgn = math.radians(float(limit_margin_deg))
        self.q_lo_hard = lims[:, 0].copy()
        self.q_hi_hard = lims[:, 1].copy()
        self.q_lo = lims[:, 0] + mgn
        self.q_hi = lims[:, 1] - mgn

        # 预构建静态偏置变换矩阵，加速雅可比奇异值计算
        self._static_Ts = (
            make_T(np.eye(3), [0.0, 0.0, self.D1]),
            make_T(_RX_P90, [0.0, 0.0, 0.0]),
            make_T(np.eye(3), [self.A2, 0.0, 0.0]),
            make_T(np.eye(3), [self.A3, 0.0, -self.D4]),
            make_T(_RX_P90, [0.0, -self.D5, 0.0]),
            make_T(_RX_N90, [0.0, self.D6, 0.0]),
        )

    @classmethod
    def from_config(cls, cfg: Dict[str, Any], limit_margin_deg: Optional[float] = None) -> 'Zu7Kinematics':
        """直接从统一配置字典构造 Zu7Kinematics 实例。"""
        ac = cfg['arm_model']
        mgn = float(ac.get('min_limit_margin_deg', 5.0)) if limit_margin_deg is None else float(limit_margin_deg)
        return cls(
            kin_cfg=ac['kinematics'],
            joint_limits_deg=ac['joint_limits_deg'],
            limit_margin_deg=mgn,
            min_sing=0.04,
        )

    def fk_links(self, q: Sequence[float]) -> Dict[str, np.ndarray]:
        """计算 Link_0 ~ Link_6 在 Link_0 坐标系下的 4x4 齐次位姿字典。"""
        q1, q2, q3, q4, q5, q6 = [float(v) for v in q]
        T0 = np.eye(4, dtype=np.float64)
        T1 = T0 @ make_T(rot_z(q1), [0.0, 0.0, self.D1])
        T2 = T1 @ make_T(_RX_P90 @ rot_z(q2), [0.0, 0.0, 0.0])
        T3 = T2 @ make_T(rot_z(q3), [self.A2, 0.0, 0.0])
        T4 = T3 @ make_T(rot_z(q4), [self.A3, 0.0, -self.D4])
        T5 = T4 @ make_T(_RX_P90 @ rot_z(q5), [0.0, -self.D5, 0.0])
        T6 = T5 @ make_T(_RX_N90 @ rot_z(q6), [0.0, self.D6, 0.0])
        return {
            'Link_0': T0, 'Link_1': T1, 'Link_2': T2,
            'Link_3': T3, 'Link_4': T4, 'Link_5': T5, 'Link_6': T6,
        }

    def linear_jacobian_sv_min(self, q: Sequence[float]) -> float:
        """计算法兰 Link_6 处 3x6 线速度几何雅可比的最小奇异值 σ_min。"""
        T = np.eye(4, dtype=np.float64)
        z_axes = []
        origins = []
        for k in range(6):
            T = T @ self._static_Ts[k]
            z_axes.append(T[:3, 2].copy())
            origins.append(T[:3, 3].copy())
            T = T @ make_T(rot_z(float(q[k])), [0.0, 0.0, 0.0])
        p_end = T[:3, 3]
        Jv = np.zeros((3, 6), dtype=np.float64)
        for k in range(6):
            Jv[:, k] = np.cross(z_axes[k], p_end - origins[k])
        return float(np.linalg.svd(Jv, compute_uv=False)[-1])

    def analytical_ik_6dof_flange(
        self,
        T_0_link6: np.ndarray,
        q_ref: Optional[Sequence[float]] = None,
    ) -> List[Tuple[np.ndarray, int]]:
        """精确 6-DoF 8 分支解析逆解：给定 T_{Link_0 <- Link_6}，返回 [(q_rad, branch_id), ...]。

        branch_id 位编码：bit2=肩左/右，bit1=腕正/反，bit0=肘上/下。
        """
        R6 = T_0_link6[:3, :3]
        p6 = T_0_link6[:3, 3]
        g6 = unit(R6[:, 2])
        x6_des = unit(R6[:, 0])

        p5 = p6 - self.D6 * g6
        r_xy2 = float(p5[0] * p5[0] + p5[1] * p5[1])
        if r_xy2 < self.D4 * self.D4 + 1e-8:
            return []
        root_xy = math.sqrt(r_xy2 - self.D4 * self.D4)
        base_ang = math.atan2(float(p5[1]), float(p5[0]))

        sols: List[Tuple[np.ndarray, int]] = []
        for sh_bit, sh_sign in ((1, +1.0), (0, -1.0)):
            q1 = _fit_joint(
                base_ang - math.atan2(self.D4, sh_sign * root_xy),
                self.q_lo[0], self.q_hi[0],
                None if q_ref is None else q_ref[0],
            )
            if q1 is None:
                continue
            c1, s1 = math.cos(q1), math.sin(q1)
            x5_1 = c1 * p5[0] + s1 * p5[1]
            z5_1 = p5[2]
            gx1 = c1 * g6[0] + s1 * g6[1]
            gy1 = -s1 * g6[0] + c1 * g6[1]
            gz1 = g6[2]
            if abs(gy1) > 1.0 - 1e-7:
                continue
            q5_abs = math.acos(max(-1.0, min(1.0, -float(gy1))))
            if math.sin(q5_abs) < self.min_sing:
                continue

            for wr_bit, wr_sign in ((1, +1.0), (0, -1.0)):
                q5 = _fit_joint(
                    wr_sign * q5_abs,
                    self.q_lo[4], self.q_hi[4],
                    None if q_ref is None else q_ref[4],
                )
                if q5 is None:
                    continue
                s5 = math.sin(q5)
                q234 = math.atan2(-float(gz1) / s5, -float(gx1) / s5)
                c234, s234 = math.cos(q234), math.sin(q234)
                wx = x5_1 - self.D5 * s234
                wz = (z5_1 - self.D1) + self.D5 * c234
                cos_q3 = (wx * wx + wz * wz - self.A2 * self.A2 - self.A3 * self.A3) / (2.0 * self.A2 * self.A3)
                if abs(cos_q3) > 1e-6 + 1.0 or abs(cos_q3) > 1.0 - 1e-6:
                    continue
                q3_abs = math.acos(max(-1.0, min(1.0, float(cos_q3))))
                if math.sin(q3_abs) < self.min_sing:
                    continue

                for el_bit, el_sign in ((1, +1.0), (0, -1.0)):
                    q3 = el_sign * q3_abs
                    if not (self.q_lo[2] + 1e-5 <= q3 <= self.q_hi[2] - 1e-5):
                        continue
                    q2 = _fit_joint(
                        math.atan2(wz, wx) - math.atan2(self.A3 * math.sin(q3), self.A2 + self.A3 * math.cos(q3)),
                        self.q_lo[1], self.q_hi[1],
                        None if q_ref is None else q_ref[1],
                    )
                    if q2 is None:
                        continue
                    q4 = _fit_joint(
                        q234 - q2 - q3,
                        self.q_lo[3], self.q_hi[3],
                        None if q_ref is None else q_ref[3],
                    )
                    if q4 is None:
                        continue
                    T6_zero = self.fk_links([q1, q2, q3, q4, q5, 0.0])['Link_6']
                    R6_0 = T6_zero[:3, :3]
                    q6_raw = math.atan2(float(np.dot(R6_0[:, 1], x6_des)), float(np.dot(R6_0[:, 0], x6_des)))
                    q6 = _fit_joint(
                        q6_raw,
                        self.q_lo[5], self.q_hi[5],
                        None if q_ref is None else q_ref[5],
                    )
                    if q6 is None:
                        continue
                    q_sol = np.array([q1, q2, q3, q4, q5, q6], dtype=np.float64)
                    bid = (sh_bit << 2) | (wr_bit << 1) | el_bit
                    sols.append((q_sol, bid))
        return sols

    def within_hard_limits(self, q: Sequence[float]) -> bool:
        """检查 6 轴关节角是否严格落在硬限位范围内。"""
        qa = np.asarray(q, dtype=np.float64)
        return bool(np.all(qa >= self.q_lo_hard) and np.all(qa <= self.q_hi_hard))

    def within_soft_limits(self, q: Sequence[float]) -> bool:
        """检查 6 轴关节角是否落在软限位安全范围内。"""
        qa = np.asarray(q, dtype=np.float64)
        return bool(np.all(qa >= self.q_lo) and np.all(qa <= self.q_hi))

    def min_limit_margin_deg(self, q: Sequence[float]) -> float:
        """返回 6 个关节距离各自硬限位的最小角度裕度（度）。"""
        qa = np.asarray(q, dtype=np.float64)
        margins = np.minimum(qa - self.q_lo_hard, self.q_hi_hard - qa)
        return float(math.degrees(float(np.min(margins))))

    def verify_fk_against_urdf(self, urdf_path: str, n_samples: int = 200, seed: int = 42) -> Tuple[float, float]:
        """直接解析 URDF XML 关节树并与本解析 FK 对比 n_samples 组随机关节角误差。"""
        root = ET.parse(urdf_path).getroot()
        joints = {j.get('name'): j for j in root.findall('joint')}

        def fk_urdf(q: Sequence[float]) -> np.ndarray:
            T = np.eye(4, dtype=np.float64)
            for k, jn in enumerate(ARM_JOINT_NAMES):
                j = joints[jn]
                o = j.find('origin')
                xyz = [float(v) for v in (o.get('xyz', '0 0 0') if o is not None else '0 0 0').split()]
                rpy = [float(v) for v in (o.get('rpy', '0 0 0') if o is not None else '0 0 0').split()]
                T = T @ xyzrpy_to_T(xyz, rpy) @ make_T(rot_z(float(q[k])), [0.0, 0.0, 0.0])
            return T

        rng = np.random.default_rng(seed)
        max_pos_err = 0.0
        max_rot_err = 0.0
        for _ in range(n_samples):
            q = rng.uniform(self.q_lo, self.q_hi)
            Tu = fk_urdf(q)
            Ta = self.fk_links(q)['Link_6']
            max_pos_err = max(max_pos_err, float(np.linalg.norm(Tu[:3, 3] - Ta[:3, 3])))
            R_diff = Tu[:3, :3].T @ Ta[:3, :3]
            tr = max(-1.0, min(1.0, 0.5 * (float(np.trace(R_diff)) - 1.0)))
            max_rot_err = max(max_rot_err, math.acos(tr))
        return max_pos_err, max_rot_err
