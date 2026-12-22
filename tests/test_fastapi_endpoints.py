"""
================================================================================
测试：tests/test_fastapi_endpoints.py
覆盖项：
  使用 FastAPI TestClient 验证全部 /api/v1/* 路由、资产安全下载、单缝扫描详情、
  焊缝顺序秒级更新、单工件异步重算轮询、前后覆盖率对比以及 JSON / HTML 报告导出。
================================================================================
"""
import re
import time
from fastapi.testclient import TestClient

from server.main import create_app


def test_fastapi_full_workflow_and_exports():
    app = create_app()
    client = TestClient(app)

    # 1. 健康检查与场景清单（同时兼容本地真实资产与零真实资产占位模式）
    r = client.get('/api/v1/health')
    assert r.status_code == 200
    health = r.json()
    assert health['status'] == 'ok'
    assert health['ros2_dependency'] is False

    r = client.get('/api/v1/scenes')
    assert r.status_code == 200
    scenes = r.json()
    assert len(scenes) == 1
    first_wp = scenes[0]['available_workpieces'][0]

    r = client.get('/api/v1/config/default')
    assert r.status_code == 200
    assert r.json()['arm_mass_audit']['real_total_mass_kg'] == 22.0

    # 2. 轻量化 3D 资产清单、正常下载与路径穿越拦截
    r = client.get('/api/v1/assets/manifest')
    assert r.status_code == 200
    manifest = r.json()
    assert manifest['total_files'] >= 20
    first_rel = manifest['files'][0]['rel_path']
    r_dl = client.get(f'/api/v1/assets/file/{first_rel}')
    assert r_dl.status_code == 200 and len(r_dl.content) > 0
    r_bad = client.get('/api/v1/assets/file/../../README.md')
    assert r_bad.status_code == 404

    # 3. 提交单工件异步快速重算（携带自定义 n=3 与焊接步距）并轮询至成功
    base_id = health.get('current_plan_id')
    r_job = client.post(
        '/api/v1/jobs/replan',
        json={
            'active_workpieces': [first_wp],
            'fov_hard_constraint': True,
            'capture_num_viewpoints': 3,
            'weld_step_m': 0.012,
            'quality': 'fast_preview',
            'base_plan_id': base_id,
            'note': 'API 单工件三阶段 n=3 测试',
        },
    )
    assert r_job.status_code == 200
    job_id = r_job.json()['job_id']

    final_job = None
    last_st = None
    for _ in range(360):
        st = client.get(f'/api/v1/jobs/{job_id}').json()
        last_st = st
        if st['state'] in ('succeeded', 'failed'):
            final_job = st
            break
        time.sleep(0.5)
    assert final_job is not None and final_job['state'] == 'succeeded', f'重算失败: final={final_job}, last={last_st}'
    target_id = final_job['plan_id']

    # 4. 当前任务包与单焊缝三阶段（采集 + 焊接）详情查询
    r = client.get(f'/api/v1/plans/{target_id}')
    assert r.status_code == 200
    cur_plan = r.json()
    assert cur_plan['metadata']['planning_params']['capture_num_viewpoints'] == 3
    covered_seam = next(a['seam_id'] for a in cur_plan['reachability_audit'] if a['status'] != 'unreachable')

    r_scan = client.get(f'/api/v1/plans/{target_id}/seams/{covered_seam}/scan')
    assert r_scan.status_code == 200
    scan_detail = r_scan.json()
    assert scan_detail['seam_id'] == covered_seam
    assert len(scan_detail['station_scans']) >= 1
    st0_detail = scan_detail['station_scans'][0]
    assert st0_detail['capture_plan']['requested_n'] == 3
    assert len(st0_detail['capture_plan']['viewpoints']) >= 1
    assert len(st0_detail['weld_tasks'][0]['weld_trajectory']['waypoints']) >= 2

    # 5. 焊缝顺序秒级更新接口与前后方案对比
    r_ord = client.post(
        f'/api/v1/plans/{target_id}/seam-order',
        json={'seam_order': [covered_seam], 'enforce_strict_seam_order': True, 'recompute_stations': False},
    )
    assert r_ord.status_code == 200
    ord_data = r_ord.json()
    assert ord_data['mode'] == 'instant_reorder'
    assert ord_data['plan']['reachability_audit'][0]['seam_id'] == covered_seam
    reordered_id = ord_data['plan']['metadata']['plan_id']

    cmp_base = base_id or target_id
    cmp_target = target_id if base_id else reordered_id
    r_cmp = client.get(f'/api/v1/plans/compare?base_id={cmp_base}&target_id={cmp_target}')
    assert r_cmp.status_code == 200
    assert r_cmp.json()['target_workpieces'] == [first_wp]

    # 6. 导出精简带注释团队交付 JSON（默认 format=handoff）与单文件离线 HTML 报告（校验零外链）
    r_json = client.get(f'/api/v1/plans/{target_id}/export/json')
    assert r_json.status_code == 200
    handoff_data = r_json.json()
    assert '_field_comments' in handoff_data
    assert handoff_data['schema_version'] == '0.2.0'
    assert handoff_data['robot_config']['dog_to_arm_xyz_m'] == [0.0, 0.0, 0.0814]
    st_h = handoff_data['stations'][0]
    assert 'stage1_dog_navigation' in st_h
    assert 'stage2_capture_registration' in st_h
    assert 'stage3_welding_tasks' in st_h
    assert st_h['stage2_capture_registration']['requested_n'] == 3
    assert 'point_state_codes' not in r_json.text
    assert 'pts_map_m' not in r_json.text

    r_full = client.get(f'/api/v1/plans/{target_id}/export/json?format=full')
    assert r_full.status_code == 200
    assert 'reachability_audit' in r_full.json()

    r_html = client.get(f'/api/v1/plans/{target_id}/export/html')
    assert r_html.status_code == 200
    assert '<html' in r_html.text.lower()
    assert not re.search(r'https?://', r_html.text), '离线 HTML 报告不应含外部链接'
