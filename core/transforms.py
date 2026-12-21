"""
================================================================================
文件：core/transforms.py
用途：刚体 SE(3) 数学运算、姿态表示（固定轴 XYZ 欧拉角 / 单位四元数）与
      map <-> workpiece_frame 双向精确坐标变换。
说明：
  - 所有内部计算采用 float64，保证双向坐标变换往返误差 < 1e-12 m（远严于 1e-6 m 门禁）；
  - 欧拉角统一采用固定轴 XYZ（等价内旋 ZYX），与 JAKA SDK rx/ry/rz 及 URDF rpy 一致。
================================================================================
"""
import math
from typing import Dict, List, Sequence, Tuple

import numpy as np


def unit(v: Sequence[float]) -> np.ndarray:
    """返回向量 v 的单位向量；若模长近零则原样返回避免除零。"""
    arr = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    return arr / n if n > 1e-12 else arr.copy()


def wrap_pi(angle_rad: float) -> float:
    """将任意弧度角归一化至 (-pi, pi] 区间。"""
    return float((float(angle_rad) + math.pi) % (2.0 * math.pi) - math.pi)


def smoothstep(s: float) -> float:
    """三次 Hermite 平滑插值函数 s in [0, 1] -> [0, 1]，起止一阶导数为 0。"""
    s = max(0.0, min(1.0, float(s)))
    return s * s * (3.0 - 2.0 * s)


def rot_x(a: float) -> np.ndarray:
    """绕局部 X 轴旋转 a (rad) 的 3x3 旋转矩阵。"""
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def rot_y(a: float) -> np.ndarray:
    """绕局部 Y 轴旋转 a (rad) 的 3x3 旋转矩阵。"""
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rot_z(a: float) -> np.ndarray:
    """绕局部 Z 轴旋转 a (rad) 的 3x3 旋转矩阵。"""
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def rpy_to_rot(r: float, p: float, y: float) -> np.ndarray:
    """固定轴 XYZ（等价内旋 ZYX）欧拉角 (roll, pitch, yaw) [rad] -> 3x3 旋转矩阵。"""
    return rot_z(y) @ rot_y(p) @ rot_x(r)


def rot_to_rpy(R: np.ndarray) -> List[float]:
    """3x3 旋转矩阵 -> 固定轴 XYZ（等价内旋 ZYX）欧拉角 [rx, ry, rz] [rad]。"""
    sy = math.hypot(float(R[0, 0]), float(R[1, 0]))
    if sy > 1e-9:
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
        pitch = math.atan2(-float(R[2, 0]), sy)
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        roll = math.atan2(-float(R[1, 2]), float(R[1, 1]))
        pitch = math.atan2(-float(R[2, 0]), sy)
        yaw = 0.0
    return [float(roll), float(pitch), float(yaw)]


def rot_to_quat_xyzw(R: np.ndarray) -> List[float]:
    """3x3 旋转矩阵 -> 单位四元数 [qx, qy, qz, qw]（约定 qw >= 0 消除双覆盖符号抖动）。"""
    R = np.asarray(R, dtype=np.float64)
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = float(R[2, 1] - R[1, 2]) / s
        qy = float(R[0, 2] - R[2, 0]) / s
        qz = float(R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + float(R[0, 0] - R[1, 1] - R[2, 2])) * 2.0
        qw = float(R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = float(R[0, 1] + R[1, 0]) / s
        qz = float(R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + float(R[1, 1] - R[0, 0] - R[2, 2])) * 2.0
        qw = float(R[0, 2] - R[2, 0]) / s
        qx = float(R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = float(R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + float(R[2, 2] - R[0, 0] - R[1, 1])) * 2.0
        qw = float(R[1, 0] - R[0, 1]) / s
        qx = float(R[0, 2] + R[2, 0]) / s
        qy = float(R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n > 1e-12:
        q /= n
    if q[3] < 0.0:
        q = -q
    return [float(v) for v in q]


def quat_xyzw_to_rot(q: Sequence[float]) -> np.ndarray:
    """单位四元数 [qx, qy, qz, qw] -> 3x3 旋转矩阵。"""
    arr = np.asarray(q, dtype=np.float64)
    arr = arr / max(1e-12, float(np.linalg.norm(arr)))
    x, y, z, w = arr
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w),       2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w),       2.0 * (y * z + x * w),       1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def make_T(R: np.ndarray, t: Sequence[float]) -> np.ndarray:
    """由 3x3 旋转矩阵与 3D 平移向量构造 4x4 齐次变换矩阵。"""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64)
    T[:3, 3] = np.asarray(t, dtype=np.float64)
    return T


def inv_T(T: np.ndarray) -> np.ndarray:
    """刚体 4x4 齐次变换矩阵的解析逆（避免数值求逆漂移）。"""
    Ti = np.eye(4, dtype=np.float64)
    R = T[:3, :3]
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ T[:3, 3]
    return Ti


def xyzrpy_to_T(xyz: Sequence[float], rpy_rad: Sequence[float]) -> np.ndarray:
    """由位置 xyz (m) 与固定轴 XYZ 欧拉角 rpy (rad) 构造 4x4 变换矩阵。"""
    return make_T(rpy_to_rot(rpy_rad[0], rpy_rad[1], rpy_rad[2]), xyz)


def T_to_pose6d_dict(T: np.ndarray, decimals: int = 6) -> Dict[str, List[float]]:
    """将 4x4 齐次矩阵序列化为 shared.Pose6D 兼容字典（xyz_m + rpy_rad + quat_xyzw）。"""
    rpy = rot_to_rpy(T[:3, :3])
    quat = rot_to_quat_xyzw(T[:3, :3])
    return {
        'xyz_m': [round(float(T[0, 3]), decimals), round(float(T[1, 3]), decimals), round(float(T[2, 3]), decimals)],
        'rpy_rad': [round(float(v), decimals) for v in rpy],
        'quat_xyzw': [round(float(v), decimals) for v in quat],
    }


def rodrigues(v: Sequence[float], axis: Sequence[float], ang_rad: float) -> np.ndarray:
    """罗德里格旋转公式：将向量 v 绕单位轴 axis 旋转 ang_rad (rad)。"""
    v_arr = np.asarray(v, dtype=np.float64)
    k = unit(axis)
    c, s = math.cos(float(ang_rad)), math.sin(float(ang_rad))
    return v_arr * c + np.cross(k, v_arr) * s + k * float(np.dot(k, v_arr)) * (1.0 - c)


def map_pt_to_wp(T_wp_map: np.ndarray, p_map: Sequence[float]) -> np.ndarray:
    """将 map 系 3D 点变换到 workpiece_frame。"""
    p = np.asarray(p_map, dtype=np.float64)
    return T_wp_map[:3, :3] @ p + T_wp_map[:3, 3]


def wp_pt_to_map(T_map_wp: np.ndarray, p_wp: Sequence[float]) -> np.ndarray:
    """将 workpiece_frame 3D 点变换回 map 系。"""
    p = np.asarray(p_wp, dtype=np.float64)
    return T_map_wp[:3, :3] @ p + T_map_wp[:3, 3]


def map_xyyaw_to_wp(T_wp_map: np.ndarray, xyyaw_map: Sequence[float], z_map: float = 0.0) -> Tuple[float, float, float]:
    """将 map 系地面平面位姿 (x, y, yaw) 精确变换至 workpiece_frame 的 (x, y, yaw)。"""
    T_map_dog = make_T(rot_z(float(xyyaw_map[2])), [float(xyyaw_map[0]), float(xyyaw_map[1]), float(z_map)])
    T_wp_dog = T_wp_map @ T_map_dog
    yaw_wp = math.atan2(float(T_wp_dog[1, 0]), float(T_wp_dog[0, 0]))
    return (float(T_wp_dog[0, 3]), float(T_wp_dog[1, 3]), float(yaw_wp))


def wp_xyyaw_to_map(T_map_wp: np.ndarray, xyyaw_wp: Sequence[float], z_wp: float = None) -> Tuple[float, float, float]:
    """将 workpiece_frame 平面位姿 (x, y, yaw) 精确反变换回 map 系 (x, y, yaw)。"""
    if z_wp is None:
        z_wp = -float(T_map_wp[2, 3])
    T_wp_dog = make_T(rot_z(float(xyyaw_wp[2])), [float(xyyaw_wp[0]), float(xyyaw_wp[1]), float(z_wp)])
    T_map_dog = T_map_wp @ T_wp_dog
    yaw_map = math.atan2(float(T_map_dog[1, 0]), float(T_map_dog[0, 0]))
    return (float(T_map_dog[0, 3]), float(T_map_dog[1, 3]), float(yaw_map))


def map_xy_to_wp(T_wp_map: np.ndarray, xy_map: Sequence[float], z_map: float = 0.0) -> List[float]:
    """将 map 系 2D 避障路径点 [x, y] 变换至 workpiece_frame [x, y]。"""
    p_wp = map_pt_to_wp(T_wp_map, [float(xy_map[0]), float(xy_map[1]), float(z_map)])
    return [float(p_wp[0]), float(p_wp[1])]


def wp_xy_to_map(T_map_wp: np.ndarray, xy_wp: Sequence[float], z_wp: float = None) -> List[float]:
    """将 workpiece_frame 2D 路径点 [x, y] 变换回 map 系 [x, y]。"""
    if z_wp is None:
        z_wp = -float(T_map_wp[2, 3])
    p_map = wp_pt_to_map(T_map_wp, [float(xy_wp[0]), float(xy_wp[1]), float(z_wp)])
    return [float(p_map[0]), float(p_map[1])]
