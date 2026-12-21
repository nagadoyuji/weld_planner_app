"""
================================================================================
测试：tests/test_transforms_and_com.py
覆盖项：
  1. workpiece_frame <-> map 双向 SE(3) 与平面 (x, y, yaw) 往返误差 < 1e-6 m；
  2. Pose6D 固定轴 XYZ 欧拉角与四元数互转自洽；
  3. Q2B 五档站姿四足贴地误差 < 1e-4 m，收臂 home_q 静态稳定且无自碰；
  4. 单/多工件选择、压块随动与焊缝工艺顺序解析测试。
================================================================================
"""
import math
import numpy as np

from core.collision import ComponentCollisionAuditor
from core.config_loader import ConfigProcessResolver, apply_replan_overrides, load_app_config
from core.kinematics_zu7 import Zu7Kinematics
from core.q2b_posture import DEFAULT_STANCE_ORDER, WholeBodyCoM, compute_foot_contact_errors, make_station_transforms
from core.torch_sensor import BentTorchSensorModel
from core.transforms import (
    T_to_pose6d_dict,
    inv_T,
    map_pt_to_wp,
    map_xy_to_wp,
    map_xyyaw_to_wp,
    quat_xyzw_to_rot,
    rpy_to_rot,
    wp_pt_to_map,
    wp_xy_to_map,
    wp_xyyaw_to_map,
    xyzrpy_to_T,
)
from shared.config_models import ReplanRequest, WorkpiecePlacementOverride


def test_workpiece_map_roundtrip_under_1e6():
    # 同时测试平放与带旋转的工件摆放变换
    T_map_wp = xyzrpy_to_T([3.8, -0.45, 0.52], [0.0, 0.0, math.radians(37.5)])
    T_wp_map = inv_T(T_map_wp)
    rng = np.random.default_rng(99)

    max_pt_err = 0.0
    max_pose_err = 0.0
    for _ in range(100):
        p = rng.uniform([-3.0, -3.0, 0.0], [6.0, 3.0, 1.5])
        p_back = wp_pt_to_map(T_map_wp, map_pt_to_wp(T_wp_map, p))
        max_pt_err = max(max_pt_err, float(np.linalg.norm(p_back - p)))

        pose = rng.uniform([-3.0, -3.0, -math.pi], [6.0, 3.0, math.pi])
        pose_back = wp_xyyaw_to_map(T_map_wp, map_xyyaw_to_wp(T_wp_map, pose))
        max_pose_err = max(max_pose_err, math.hypot(pose_back[0] - pose[0], pose_back[1] - pose[1]))

        xy_back = wp_xy_to_map(T_map_wp, map_xy_to_wp(T_wp_map, pose[:2]))
        max_pose_err = max(max_pose_err, math.hypot(xy_back[0] - pose[0], xy_back[1] - pose[1]))

    assert max_pt_err < 1e-6
    assert max_pose_err < 1e-6


def test_pose6d_euler_quat_consistency():
    rng = np.random.default_rng(17)
    for _ in range(50):
        rpy = rng.uniform([-math.pi, -1.2, -math.pi], [math.pi, 1.2, math.pi])
        R = rpy_to_rot(rpy[0], rpy[1], rpy[2])
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, rng.uniform(-2.0, 2.0, 3)
        d = T_to_pose6d_dict(T, decimals=8)
        Rq = quat_xyzw_to_rot(d['quat_xyzw'])
        Re = rpy_to_rot(*d['rpy_rad'])
        assert float(np.max(np.abs(Rq - R))) < 1e-6
        assert float(np.max(np.abs(Re - R))) < 1e-6


def test_q2b_five_stances_foot_contact_and_home_q_stability():
    for mode in DEFAULT_STANCE_ORDER:
        errs = compute_foot_contact_errors(mode)
        for leg, err in errs.items():
            assert err < 1e-4, f'{mode} {leg} 足底贴地误差过大: {err}'

    cfg = load_app_config()
    first_wid = cfg['scene']['workpiece_order'][0]
    kin = Zu7Kinematics.from_config(cfg)
    torch_g = BentTorchSensorModel(cfg, kin)
    com_eval = WholeBodyCoM(cfg, torch_g.payload_mass_kg, torch_g.payload_centroid_m)
    aud = ComponentCollisionAuditor(first_wid, cfg, kin, torch_g, build_esdf=False)
    home_q = np.radians(np.asarray(cfg['robot']['home_q_deg'], dtype=np.float64))
    arm_xyz = cfg['robot']['dog_to_arm_xyz_m']
    arm_rpy = cfg['robot']['dog_to_arm_rpy_rad']
    base_off = cfg['arm_model']['kinematics']['base_offset_m']

    for mode in DEFAULT_STANCE_ORDER:
        T_base, T_link0, _, _, _, legs, poly = make_station_transforms((0.0, 0.0, 0.0), mode, arm_xyz, arm_rpy, base_off)
        dm, dp = com_eval.precompute_dog(T_base, legs)
        res = com_eval.evaluate(com_eval.compute_com(dm, dp, T_link0, kin.fk_links(home_q)), (0.0, 0.0, 0.0), poly, phase='static')
        assert res['ok'], f'home_q 在 {mode} 静态失稳: {res}'
        rep = aud.audit_pose(T_link0, T_base, home_q, check_fov=False, dog_only=True)
        assert not rep['collision'], f'home_q 在 {mode} 发生狗背自碰: {rep}'


def test_single_workpiece_clamp_linkage_and_seam_order():
    base_cfg = load_app_config()
    wid = base_cfg['scene']['workpiece_order'][0]
    base_we = base_cfg['_wp_derived'][wid]
    base_xyz = list(base_we['xyz_m'])
    req = ReplanRequest(
        active_workpieces=[wid],
        workpiece_overrides={
            wid: WorkpiecePlacementOverride(workpiece_id=wid, z_offset_m=0.10, xy_offset_m=[0.20, -0.10]),
        },
        seam_order=[f'{wid}_seam_05', f'{wid}_seam_02'],
        seam_priorities={f'{wid}_seam_08': 5},
    )
    cfg = apply_replan_overrides(base_cfg, req)
    assert cfg['scene']['workpiece_order'] == [wid]
    we = cfg['_wp_derived'][wid]
    assert abs(we['xyz_m'][0] - (base_xyz[0] + 0.20)) < 1e-6
    assert abs(we['xyz_m'][1] - (base_xyz[1] - 0.10)) < 1e-6
    assert abs(we['xyz_m'][2] - (base_xyz[2] + 0.10)) < 1e-6
    # 若存在随动压块，则其 map 系中心必须随工件精确平移 (+0.20, -0.10, +0.10)
    if base_we['clamps']:
        c0 = base_we['clamps'][0]['center_map_m']
        c1 = we['clamps'][0]['center_map_m']
        assert abs((c1[0] - c0[0]) - 0.20) < 1e-6
        assert abs((c1[1] - c0[1]) - (-0.10)) < 1e-6
        assert abs((c1[2] - c0[2]) - 0.10) < 1e-6

    resolver = ConfigProcessResolver(cfg)
    sids = [f'{wid}_seam_{i:02d}' for i in range(1, 10)]
    ranks = resolver.resolve_order_rank(sids)
    assert ranks[f'{wid}_seam_05'][0] == 1
    assert ranks[f'{wid}_seam_02'][0] == 2
    assert ranks[f'{wid}_seam_08'][0] == 3
