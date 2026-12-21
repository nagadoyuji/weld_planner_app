"""
================================================================================
测试：tests/test_kinematics_and_mass.py
覆盖项：
  1. JAKA Zu7 实机质量归一化（91.9115 kg -> 22.0000 kg，整机 84.60 kg）；
  2. Zu7Kinematics FK vs assets/urdf/jaka_zu7.urdf 200 随机位姿对齐误差 < 1e-4 m；
  3. 8 分支解析 IK 100 组随机位姿往返精度 < 1e-10 m；
  4. IL-PF170 扫描焦点坐标系几何自洽性（0.170 m 与 0.185 m 精确落在光轴上）。
================================================================================
"""
import math
import numpy as np

from core.config_loader import load_app_config, resolve_app_path
from core.kinematics_zu7 import Zu7Kinematics
from core.q2b_posture import WholeBodyCoM
from core.torch_sensor import BentTorchSensorModel


def test_zu7_mass_normalization_and_whole_body_mass():
    cfg = load_app_config()
    norm_links = cfg['_arm_link_masses_norm']
    audit = cfg['_arm_mass_audit']
    assert abs(audit['urdf_raw_mass_kg'] - 91.9115) < 1e-3
    assert abs(audit['real_total_mass_kg'] - 22.0) < 1e-6
    assert abs(sum(m for m, _ in norm_links.values()) - 22.0) < 1e-6

    kin = Zu7Kinematics.from_config(cfg)
    torch_g = BentTorchSensorModel(cfg, kin)
    com_eval = WholeBodyCoM(cfg, torch_g.payload_mass_kg, torch_g.payload_centroid_m)
    # Q2B 60.5 + Zu7 22.0 + 末端(焊枪 1.65 + IL-PF170 0.45) = 84.60 kg
    assert abs(com_eval.total_mass_kg - 84.6) < 1e-3


def test_zu7_fk_matches_urdf_under_1e4():
    cfg = load_app_config()
    kin = Zu7Kinematics.from_config(cfg)
    urdf_path = resolve_app_path(cfg['arm_model']['urdf_path'], cfg['app_root'])
    max_pos_err, max_rot_err = kin.verify_fk_against_urdf(urdf_path, n_samples=200, seed=42)
    assert max_pos_err < 1e-4, f'FK 位置误差超标: {max_pos_err}'
    assert max_rot_err < 1e-4, f'FK 姿态误差超标: {max_rot_err}'


def test_zu7_analytical_ik_roundtrip():
    cfg = load_app_config()
    kin = Zu7Kinematics.from_config(cfg)
    rng = np.random.default_rng(7)
    checked = 0
    max_err = 0.0
    for _ in range(160):
        q = rng.uniform(kin.q_lo + 0.15, kin.q_hi - 0.15)
        if abs(math.sin(q[2])) < 0.15 or abs(math.sin(q[4])) < 0.15:
            continue
        T6 = kin.fk_links(q)['Link_6']
        sols = kin.analytical_ik_6dof_flange(T6, q_ref=q)
        assert sols, '非奇异随机位姿未求得解析逆解'
        best_err = min(float(np.linalg.norm(kin.fk_links(qs)['Link_6'][:3, 3] - T6[:3, 3])) for qs, _ in sols)
        max_err = max(max_err, best_err)
        checked += 1
        if checked >= 100:
            break
    assert checked >= 100
    assert max_err < 1e-10, f'IK 往返误差超标: {max_err}'


def test_scan_focus_lies_on_laser_optical_axis():
    cfg = load_app_config()
    kin = Zu7Kinematics.from_config(cfg)
    torch_g = BentTorchSensorModel(cfg, kin)

    # 1. 在标称工作距 0.170 m 处，激光焦点精确位于 TCP 前方 +30 mm
    T_tcp = torch_g.T_6_tcp
    T_f170 = torch_g.T_6_scan_focus(0.170)
    delta_in_tcp = T_tcp[:3, :3].T @ (T_f170[:3, 3] - T_tcp[:3, 3])
    assert np.allclose(delta_in_tcp, [0.030, 0.0, 0.0], atol=1e-9)

    # 2. 在默认扫描工作距 0.185 m 处，激光焦点精确位于传感器光轴 +Z_sensor * 0.185 m
    T_sen = torch_g.T_6_sensor
    T_f185 = torch_g.T_6_scan_focus(0.185)
    ray_pt = T_sen[:3, 3] + T_sen[:3, 2] * 0.185
    assert float(np.linalg.norm(T_f185[:3, 3] - ray_pt)) < 1e-9
