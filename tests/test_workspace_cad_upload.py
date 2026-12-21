"""
================================================================================
测试：tests/test_workspace_cad_upload.py
覆盖项：
  1. 模拟“从 Git 克隆且本地零真实 CAD 资产”的干净工作区：自动进入 synthetic_demo
     占位模式、生成合规 URDF 与几何占位网格、FK 精度 < 1e-4 m、FastAPI 正常启动；
  2. 验证硬件 / 工件 / 环境 CAD 的上传、替换、焊缝 JSON 导入、6-DoF 实时调位与缩放；
  3. 验证上传的 3D 环境障碍 CAD 真实接入 2D A* 避障盒（extract_env_boxes_2d）与
     3D 碰撞审查器（ComponentCollisionAuditor：置入障碍即检出碰撞，移开或禁用后恢复无碰）；
  4. 验证工作区参数化障碍盒增删、硬件外参/自重归一化更新与重置功能。
================================================================================
"""
import io
import json
import os
import shutil
import tempfile

import numpy as np
import trimesh
from fastapi.testclient import TestClient

from core.collision import ComponentCollisionAuditor
from core.config_loader import load_app_config
from core.kinematics_zu7 import Zu7Kinematics
from core.nav2d import extract_env_boxes_2d
from core.q2b_posture import make_station_transforms
from core.torch_sensor import BentTorchSensorModel
from server.main import create_app


def _make_clean_repo_copy(dst_root: str) -> None:
    """在临时目录构造仅含 configs YAML、完全不含任何真实 assets CAD 的干净仓库副本。"""
    src_cfg = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'configs'))
    dst_cfg = os.path.join(dst_root, 'configs')
    os.makedirs(dst_cfg, exist_ok=True)
    for fn in ('hardware_q2b_zu7.yaml', 'scene_p0b_e54.yaml', 'process_and_scan.yaml'):
        shutil.copy2(os.path.join(src_cfg, fn), os.path.join(dst_cfg, fn))
    os.makedirs(os.path.join(dst_root, 'assets'), exist_ok=True)


def _box_stl_bytes(extents=(0.8, 0.5, 0.12), shift=(0.0, 0.0, 0.06)) -> bytes:
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation(shift)
    buf = io.BytesIO()
    mesh.export(buf, file_type='stl')
    return buf.getvalue()


def test_fresh_clone_zero_real_assets_synthetic_demo_mode():
    with tempfile.TemporaryDirectory() as tmp_root:
        _make_clean_repo_copy(tmp_root)
        cfg = load_app_config(app_root=tmp_root)
        assert cfg['_asset_mode'] == 'synthetic_demo'
        assert 'demo_tray' in cfg['scene']['workpieces']

        # 验证占位 URDF 与 Zu7 运动学模型依然严格对齐 < 1e-4 m
        kin = Zu7Kinematics.from_config(cfg)
        urdf_abs = os.path.normpath(os.path.join(tmp_root, cfg['arm_model']['urdf_path']))
        pos_err, rot_err = kin.verify_fk_against_urdf(urdf_abs, n_samples=60, seed=7)
        assert pos_err < 1e-4 and rot_err < 1e-4

        # FastAPI 在零真实资产环境下正常启动并列出占位资产清单
        app = create_app(app_root=tmp_root)
        client = TestClient(app)
        h = client.get('/api/v1/health').json()
        assert h['status'] == 'ok'
        assert h['asset_mode'] == 'synthetic_demo'

        ws = client.get('/api/v1/workspace/state').json()
        assert ws['asset_mode'] == 'synthetic_demo'
        assert len(ws['workpieces']) == 1
        assert ws['workpieces'][0]['workpiece_id'] == 'demo_tray'
        assert ws['workpieces'][0]['seam_count'] == 4
        assert ws['workpieces'][0]['enable_workstand'] is False
        assert ws['workpieces'][0]['clamps'] == []
        assert len(ws['workpieces'][0]['seams_preview_wp']) == 4

        man = client.get('/api/v1/assets/manifest').json()
        assert man['total_files'] >= 20


def test_upload_replace_reposition_workpiece_hardware_and_env_cad_with_physics():
    with tempfile.TemporaryDirectory() as tmp_root:
        _make_clean_repo_copy(tmp_root)
        app = create_app(app_root=tmp_root)
        client = TestClient(app)
        jm = app.state.job_manager

        # 1. 上传全新工件 CAD（毫米模型，使用 unit_scale=0.001 自动转米）
        wp_mm_bytes = _box_stl_bytes(extents=(900.0, 600.0, 120.0), shift=(0.0, 0.0, 60.0))
        r_wp = client.post(
            '/api/v1/workspace/upload/cad-raw',
            params={'category': 'workpiece', 'filename': 'custom_tray.stl', 'item_id': 'wp_custom', 'label': '自定义托盘', 'unit_scale': 0.001},
            content=wp_mm_bytes,
            headers={'Content-Type': 'application/octet-stream'},
        )
        assert r_wp.status_code == 200, r_wp.text
        wp_res = r_wp.json()
        assert wp_res['item_id'] == 'wp_custom'
        assert wp_res['seam_count'] == 4
        assert abs((wp_res['bbox_max_m'][0] - wp_res['bbox_min_m'][0]) - 0.90) < 1e-3

        # 2. 为该工件上传自定义焊缝标注 seams.json
        custom_seams = {
            'seams': [
                {'name': 'wp_custom_s1', 'points': [[-0.3, -0.2, 0.12], [0.3, -0.2, 0.12]]},
                {'name': 'wp_custom_s2', 'points': [[-0.3, 0.2, 0.12], [0.3, 0.2, 0.12]]},
            ]
        }
        r_sm = client.post(
            '/api/v1/workspace/upload/seams-raw',
            params={'workpiece_id': 'wp_custom'},
            content=json.dumps(custom_seams).encode('utf-8'),
            headers={'Content-Type': 'application/octet-stream'},
        )
        assert r_sm.status_code == 200
        assert r_sm.json()['seam_count'] == 2

        # 3. 实时调整工件 6-DoF 位姿与缩放
        r_tf = client.put(
            '/api/v1/workspace/workpieces/wp_custom/transform',
            json={'xyz_m': [2.2, 0.4, 0.50], 'rpy_deg': [0.0, 0.0, 30.0], 'scale': 1.1, 'enabled': True},
        )
        assert r_tf.status_code == 200
        wp_entry = next(w for w in r_tf.json()['workpieces'] if w['workpiece_id'] == 'wp_custom')
        assert wp_entry['xyz_m'] == [2.2, 0.4, 0.5]
        assert wp_entry['rpy_deg'] == [0.0, 0.0, 30.0]
        assert abs(wp_entry['scale'] - 1.1) < 1e-4

        # 4. 上传环境障碍 CAD 并将其直接移到机器狗收臂手臂处，验证 2D A* 与 3D FCL 物理检出碰撞
        env_bytes = _box_stl_bytes(extents=(0.5, 0.5, 0.8), shift=(0.0, 0.0, 0.4))
        r_env = client.post(
            '/api/v1/workspace/upload/cad-raw',
            params={'category': 'environment', 'filename': 'fixture_wall.stl', 'item_id': 'obs_wall', 'label': '车间围栏'},
            content=env_bytes,
            headers={'Content-Type': 'application/octet-stream'},
        )
        assert r_env.status_code == 200

        # 将障碍移到原点 (0.0, 0.0, 0.35) 与位于原点的机器人干涉
        r_e1 = client.put(
            '/api/v1/workspace/environment/obs_wall/transform',
            json={'xyz_m': [0.0, 0.0, 0.35], 'rpy_deg': [0.0, 0.0, 15.0], 'scale': 1.0, 'enabled': True},
        )
        assert r_e1.status_code == 200
        boxes_2d = extract_env_boxes_2d(jm.base_cfg)
        assert any(b[0] < 0.0 < b[1] and b[2] < 0.0 < b[3] for b in boxes_2d)

        kin = Zu7Kinematics.from_config(jm.base_cfg)
        torch_g = BentTorchSensorModel(jm.base_cfg, kin)
        home_q = np.radians(np.asarray(jm.base_cfg['robot']['home_q_deg'], dtype=np.float64))
        T_base, T_link0, *_ = make_station_transforms(
            (0.0, 0.0, 0.0), 'stand',
            jm.base_cfg['robot']['dog_to_arm_xyz_m'],
            jm.base_cfg['robot']['dog_to_arm_rpy_rad'],
            jm.base_cfg['arm_model']['kinematics'].get('base_offset_m', [0.0, 0.0, 0.0]),
        )
        aud_hit = ComponentCollisionAuditor('wp_custom', jm.base_cfg, kin, torch_g, build_esdf=False)
        rep_hit = aud_hit.audit_pose(T_link0, T_base, home_q, check_fov=False, use_esdf_skip=False)
        assert rep_hit['collision'] is True, '移入原点后的环境 CAD 必须触发 3D 碰撞拦截'

        # 将障碍移走至远处 (6.0, 6.0, 0.0) 后，碰撞解除
        r_e2 = client.put(
            '/api/v1/workspace/environment/obs_wall/transform',
            json={'xyz_m': [6.0, 6.0, 0.0], 'enabled': True},
        )
        assert r_e2.status_code == 200
        aud_free = ComponentCollisionAuditor('wp_custom', jm.base_cfg, kin, torch_g, build_esdf=False)
        rep_free = aud_free.audit_pose(T_link0, T_base, home_q, check_fov=False, use_esdf_skip=False)
        assert rep_free['collision'] is False

        # 5. 上传替换硬件 CAD（焊枪/机器狗）并微调装臂外参与机械臂自重
        r_hw = client.post(
            '/api/v1/workspace/upload/cad-raw',
            params={'category': 'hardware_torch', 'filename': 'custom_torch.stl', 'item_id': 'custom_torch'},
            content=_box_stl_bytes(extents=(0.06, 0.06, 0.20), shift=(0.0, 0.0, 0.10)),
            headers={'Content-Type': 'application/octet-stream'},
        )
        assert r_hw.status_code == 200
        assert r_hw.json()['workspace']['hardware_custom_cad']['torch']['mesh_path'].endswith('custom_torch.stl')

        r_htf = client.put(
            '/api/v1/workspace/hardware/transform',
            json={'dog_to_arm_xyz_m': [0.05, 0.0, 0.10], 'dog_to_arm_rpy_deg': [0.0, 0.0, 10.0], 'arm_real_total_mass_kg': 25.0},
        )
        assert r_htf.status_code == 200
        hm = r_htf.json()['hardware_mounts']
        assert hm['dog_to_arm_xyz_m'] == [0.05, 0.0, 0.1]
        assert hm['arm_real_total_mass_kg'] == 25.0
        assert jm.base_cfg['_arm_mass_audit']['real_total_mass_kg'] == 25.0

        # 6. 参数化障碍盒新增、长宽高尺寸实时更新、删除与工作区重置
        r_box = client.post('/api/v1/workspace/environment/box', json={'name': '临时护栏', 'center_xyz_m': [3.0, -2.0, 0.5], 'size_xyz_m': [0.2, 1.5, 1.0]})
        assert r_box.status_code == 200
        new_oid = r_box.json()['environment_obstacles'][-1]['obstacle_id']
        r_box_rsz = client.put(
            f'/api/v1/workspace/environment/{new_oid}/transform',
            json={'xyz_m': [3.2, -1.8, 0.6], 'size_xyz_m': [1.2, 0.35, 1.4], 'rpy_deg': [0.0, 0.0, 20.0]},
        )
        assert r_box_rsz.status_code == 200
        box_entry = next(e for e in r_box_rsz.json()['environment_obstacles'] if e['obstacle_id'] == new_oid)
        assert box_entry['size_xyz_m'] == [1.2, 0.35, 1.4]
        assert client.delete(f'/api/v1/workspace/environment/{new_oid}').status_code == 200
        assert client.delete('/api/v1/workspace/workpieces/wp_custom').status_code == 200
        r_rst = client.post('/api/v1/workspace/reset')
        assert r_rst.status_code == 200
        assert r_rst.json()['hardware_mounts']['arm_real_total_mass_kg'] == 22.0
