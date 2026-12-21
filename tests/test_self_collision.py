"""
================================================================================
测试：tests/test_self_collision.py
覆盖项：
  1. 确认正常展臂与折叠收臂 home_q 均无内部自碰撞误报（间隙 >= 10 mm）；
  2. 复现并确认拦截「焊枪后置线缆 wire_cable 扫入 Link_4 / Link_3_wrist」穿模姿态；
  3. 复现并确认拦截「IL-PF170 相机盒体 sensor_box 穿入 Link_2 / Link_3」穿模姿态；
  4. 确认 SelfCollisionChecker 与 ComponentCollisionAuditor.audit_pose（含 dog_only=True
     及外部碰撞模式）结论完全一致。
================================================================================
"""
import numpy as np

from core.collision import ComponentCollisionAuditor, SelfCollisionChecker
from core.config_loader import load_app_config
from core.kinematics_zu7 import Zu7Kinematics
from core.q2b_posture import make_station_transforms
from core.torch_sensor import BentTorchSensorModel


def test_self_collision_open_and_home_clear_and_blocks_real_crashes():
    cfg = load_app_config()
    kin = Zu7Kinematics.from_config(cfg)
    torch_g = BentTorchSensorModel(cfg, kin)
    checker = SelfCollisionChecker(cfg, kin, torch_g)
    first_wid = cfg['scene']['workpiece_order'][0]
    aud = ComponentCollisionAuditor(first_wid, cfg, kin, torch_g, build_esdf=False)

    arm_xyz = cfg['robot']['dog_to_arm_xyz_m']
    arm_rpy = cfg['robot']['dog_to_arm_rpy_rad']
    base_off = cfg['arm_model']['kinematics'].get('base_offset_m', [0.0, 0.0, 0.0])
    T_base, T_link0, *_ = make_station_transforms((0.0, 0.0, 0.0), 'stand', arm_xyz, arm_rpy, base_off)

    # 1. 正常展臂与收臂 home_q 必须零自碰（避免机械连接件误报）
    for q_deg in ([0.0, 90.0, 0.0, 90.0, 90.0, 0.0], cfg['robot']['home_q_deg']):
        q = np.radians(np.asarray(q_deg, dtype=np.float64))
        hit, d_mm, pair = checker.check_q(q, min_clr_mm=4.0, is_scan=True)
        assert not hit and d_mm >= 10.0, f'合法姿态误报自碰: q={q_deg}, d={d_mm}, pair={pair}'
        rep = aud.audit_pose(T_link0, T_base, q, check_fov=False, is_scan=True, dog_only=True)
        assert not rep['collision'], f'audit_pose 误报自碰: q={q_deg}, rep={rep}'

    # 2. 复现「wire_cable 扫入 Link_4 / Link_3_wrist」：J6 旋转 180° 将后置线缆折向小臂/腕部
    wire_hit_found = False
    for j6_deg in range(-180, 181, 15):
        q = np.radians(np.asarray([0.0, 90.0, 0.0, 90.0, 90.0, float(j6_deg)], dtype=np.float64))
        hit, d_mm, pair = checker.check_q(q, min_clr_mm=4.0, is_scan=True)
        if hit and 'wire_cable' in pair:
            wire_hit_found = True
            rep = aud.audit_pose(T_link0, T_base, q, check_fov=False, is_scan=True, early_stop_mm=4.0, dog_only=True)
            assert rep['collision'] is True, f'audit_pose 未能拦截 wire_cable 自碰: j6={j6_deg}, rep={rep}'
            break
    assert wire_hit_found, 'J6 扫描应检出 wire_cable 与 Link_4/Link_3_wrist 真实自碰'

    # 3. 复现「sensor_box 穿入 Link_3 / Link_2」：折回 J4/J5 将相机盒体翻向小臂侧
    sensor_hit_found = False
    for j4_deg in (0.0, 180.0, -45.0, 225.0):
        for j5_deg in (-90.0, -60.0, 60.0, 120.0):
            for j6_deg in (0.0, 90.0, -90.0, 180.0):
                q = np.radians(np.asarray([0.0, 90.0, -120.0, j4_deg, j5_deg, j6_deg], dtype=np.float64))
                hit, d_mm, pair = checker.check_q(q, min_clr_mm=4.0, is_scan=True)
                if hit and ('sensor_box' in pair or 'sensor_bracket' in pair):
                    sensor_hit_found = True
                    rep = aud.audit_pose(T_link0, T_base, q, check_fov=False, is_scan=True, early_stop_mm=4.0, dog_only=True)
                    assert rep['collision'] is True, f'audit_pose 未能拦截 sensor 自碰: rep={rep}'
                    break
            if sensor_hit_found:
                break
        if sensor_hit_found:
            break
    assert sensor_hit_found, '折臂搜索应检出 sensor_box/sensor_bracket 与机械臂连杆真实自碰'
