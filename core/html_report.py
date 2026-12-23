"""
================================================================================
文件：core/html_report.py
用途：将 MissionPlan 渲染为单文件离线甲方评审 HTML 摘要报告（零外部 CDN 链接，
      全部 CSS / JS / SVG 内联，支持直接双击离线打开）。
展示内容：
  1. 顶部 KPI 卡片：双分母 × 双颗粒度覆盖率、焊接站位数、扫描任务数、0 碰撞/0 越限/0 失稳徽章；
  2. 2D 车间平面路线 SVG（工件轮廓、压块、焊接站位序号与站姿、站间 2D 避障路径）；
  3. 7 类不可达原因柱状图与五档站姿分布条形图；
  4. 焊接站位与精配准扫描任务清单（含工艺顺序号 weld_order、scan_mode、10 mm 路点数、
     焊接可达性结论与安全裕度）；
  5. 可按工件 / 状态 / 主因筛选的逐焊缝双重可达性诊断表。
================================================================================
"""
import html
import json
from typing import Any, Dict

from shared.mission_models import MissionPlan


def _build_light_report_data(plan: MissionPlan) -> Dict[str, Any]:
    """裁剪高密度扫描路点数组，生成轻量内嵌 JSON 供离线 HTML 交互筛选使用。"""
    p = plan.model_dump(mode='json')
    lite_stations = []
    for st in p['weld_stations']:
        cap = st.get('capture_plan') or {}
        lite_weld_tasks = []
        for t in st.get('weld_tasks', []):
            lite_weld_tasks.append({
                'task_id': t['task_id'],
                'exec_order': t['exec_order'],
                'global_exec_order': t['global_exec_order'],
                'weld_order': t['weld_order'],
                'priority': t['priority'],
                'seam_id': t['seam_id'],
                'covered_length_m': t['covered_length_m'],
                'num_waypoints': t['weld_trajectory']['num_waypoints'],
                'step_arc_m': t['weld_trajectory']['step_arc_m'],
                'weld_min_fcl_mm': t['min_fcl_clearance_mm'],
                'weld_min_tip_deg': t['min_tip_angle_deg'],
            })
        lite_tasks = []
        for t in st.get('scan_tasks', []):
            lite_tasks.append({
                'task_id': t['task_id'],
                'exec_order': t['exec_order'],
                'global_exec_order': t['global_exec_order'],
                'weld_order': t['weld_order'],
                'priority': t['priority'],
                'seam_id': t['seam_id'],
                'scan_mode': t['scan_mode'],
                'covered_length_m': t['covered_length_m'],
                'num_waypoints': t['scan_trajectory']['num_waypoints'],
                'step_arc_m': t['scan_trajectory']['step_arc_m'],
                'standoff_m': t['scan_trajectory']['standoff_m'],
                'weld_min_fcl_mm': t['weld_reachability']['min_fcl_clearance_mm'],
                'weld_min_tip_deg': t['weld_reachability']['min_tip_angle_deg'],
            })
        lite_stations.append({
            'station_id': st['station_id'],
            'exec_order': st['exec_order'],
            'workpiece_id': st['workpiece_id'],
            'workpiece_frame': st['workpiece_frame'],
            'dog_pose_wp_xyyaw': st['dog_pose_wp_xyyaw'],
            'dog_pose_map_xyyaw': st['dog_pose_map_xyyaw'],
            'stance': st['stance'],
            'stance_zh': st['stance_zh'],
            'stability': st['stability'],
            'min_fcl_clearance_mm': st['min_fcl_clearance_mm'],
            'scan_fov_valid_rate_pct': st['scan_fov_valid_rate_pct'],
            'transit_from_prev_map_xy': st['transit_from_prev_map_xy'],
            'transit_distance_m': st['transit_distance_m'],
            'capture_summary': {
                'requested_n': cap.get('requested_n', 0),
                'planned_n': cap.get('planned_n', 0),
                'cumulative_coverage_pct': cap.get('cumulative_coverage_pct', 0.0),
                'mean_feature_score': cap.get('mean_feature_score', 0.0),
            },
            'weld_tasks': lite_weld_tasks,
            'scan_tasks': lite_tasks,
        })

    lite_audit = []
    for a in p['reachability_audit']:
        lite_audit.append({
            'workpiece_id': a['workpiece_id'],
            'seam_id': a['seam_id'],
            'weld_order': a['weld_order'],
            'priority': a['priority'],
            'total_pts': a['total_pts'],
            'exposed_pts': a['exposed_pts'],
            'covered_pts': a['covered_pts'],
            'total_len_m': a['total_len_m'],
            'exposed_len_m': a['exposed_len_m'],
            'covered_len_m': a['covered_len_m'],
            'status': a['status'],
            'weld_reachable': a['weld_reachable'],
            'scan_reachable': a['scan_reachable'],
            'assigned_station_ids': a['assigned_station_ids'],
            'primary_unreachable_reason': a['primary_unreachable_reason'],
            'primary_unreachable_reason_zh': a['primary_unreachable_reason_zh'],
        })

    return {
        'schema_version': p['schema_version'],
        'scope_notice': p['scope_notice'],
        'metadata': p['metadata'],
        'start_pose_map_xyyaw': p['start_pose_map_xyyaw'],
        'workpieces': p['workpieces'],
        'weld_stations': lite_stations,
        'reachability_audit': lite_audit,
    }


def generate_html_report(plan: MissionPlan) -> str:
    """生成零外链、可离线双击浏览的甲方评审 HTML 摘要报告字符串。"""
    data = _build_light_report_data(plan)
    json_blob = json.dumps(data, ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')
    title = html.escape(f"移动焊接机器人离线规划与精配准扫描报告 - {plan.metadata.plan_id}")

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{title}</title>
<style>
  :root {{
    --bg: #0f172a; --card: #1e293b; --line: #334155; --text: #f1f5f9;
    --muted: #94a3b8; --accent: #38bdf8; --ok: #22c55e; --warn: #f59e0b; --bad: #ef4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: "Microsoft YaHei", "PingFang SC", sans-serif; background: var(--bg); color: var(--text); padding: 20px; }}
  .wrap {{ max-width: 1400px; margin: 0 auto; }}
  .header {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; border-bottom: 1px solid var(--line); padding-bottom: 14px; margin-bottom: 18px; }}
  h1 {{ margin: 0 0 6px; font-size: 22px; }}
  .sub {{ color: var(--muted); font-size: 13px; }}
  .badge {{ display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; }}
  .badge.ok {{ background: rgba(34,197,94,.18); color: #4ade80; border: 1px solid rgba(34,197,94,.4); }}
  .badge.warn {{ background: rgba(245,158,11,.18); color: #fbbf24; border: 1px solid rgba(245,158,11,.4); }}
  .badge.bad {{ background: rgba(239,68,68,.18); color: #f87171; border: 1px solid rgba(239,68,68,.4); }}
  .grid-kpi {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin-bottom: 18px; }}
  .card {{ background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px; }}
  .kpi-title {{ color: var(--muted); font-size: 12px; margin-bottom: 6px; }}
  .kpi-val {{ font-size: 24px; font-weight: 700; color: var(--accent); }}
  .kpi-sub {{ color: var(--muted); font-size: 12px; margin-top: 4px; }}
  .grid-2 {{ display: grid; grid-template-columns: 1.25fr 1fr; gap: 14px; margin-bottom: 18px; }}
  @media (max-width: 980px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
  h2 {{ margin: 0 0 12px; font-size: 16px; color: #e2e8f0; }}
  .bar-row {{ display: flex; align-items: center; gap: 10px; margin: 7px 0; font-size: 13px; }}
  .bar-lbl {{ width: 145px; color: #cbd5e1; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .bar-track {{ flex: 1; height: 14px; background: #0f172a; border-radius: 7px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 7px; }}
  .bar-num {{ width: 120px; text-align: right; color: var(--muted); font-size: 12px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid var(--line); padding: 8px 10px; text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; background: rgba(15,23,42,.55); position: sticky; top: 0; }}
  .scroll {{ max-height: 400px; overflow: auto; }}
  .filters {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 10px; }}
  select, input {{ background: #0f172a; color: var(--text); border: 1px solid var(--line); border-radius: 6px; padding: 6px 10px; font-size: 13px; }}
  svg {{ width: 100%; height: 320px; background: #0b1220; border-radius: 8px; border: 1px solid var(--line); }}
  .gate-strip {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div>
      <h1>移动焊接机器人三阶段离线规划评审报告（导航 → 采集 → 焊接）</h1>
      <div class="sub" id="subtitle"></div>
    </div>
    <div id="verdict-box"></div>
  </div>

  <div class="gate-strip" id="gate-strip"></div>
  <div class="grid-kpi" id="kpi-cards"></div>

  <div class="card" style="margin-bottom:18px;">
    <h2>分工件覆盖与作业汇总（按当前多工件执行顺序）</h2>
    <table>
      <thead>
        <tr>
          <th>顺序</th><th>工件 ID</th><th>名称</th><th>焊接站 / 采集点 / 焊段</th>
          <th>外露可接近 · 长度覆盖</th><th>外露可接近 · 整缝覆盖</th>
          <th>全量标注 · 长度覆盖</th><th>全量标注 · 整缝覆盖</th><th>主要受限原因</th>
        </tr>
      </thead>
      <tbody id="wp-summary-tbody"></tbody>
    </table>
  </div>

  <div class="grid-2">
    <div class="card">
      <h2>车间 2D 站位与避障路线示意（map 坐标系）</h2>
      <svg id="floor-svg" viewBox="0 0 800 360"></svg>
    </div>
    <div class="card">
      <h2>7 类不可达原因分布与五档站姿统计</h2>
      <div id="reason-bars"></div>
      <h2 style="margin-top:16px;">站姿选用分布</h2>
      <div id="stance-bars"></div>
    </div>
  </div>

  <div class="card" style="margin-bottom:18px;">
    <h2>三阶段任务清单：机器狗站位 → 阶段二 n 点采集 → 阶段三焊接轨迹（主基准：workpiece_frame）</h2>
    <div class="scroll">
      <table>
        <thead>
          <tr>
            <th>站序</th><th>站位 ID</th><th>工件</th><th>工件系位姿 (x, y, yaw)</th>
            <th>站姿</th><th>最小稳定角 / 裕度</th><th>最小 FCL</th><th>阶段二：点云采集</th><th>阶段三：焊接轨迹（按工艺顺序）</th>
          </tr>
        </thead>
        <tbody id="station-tbody"></tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <h2>逐焊缝双重可达性诊断与工艺顺序明细</h2>
    <div class="filters">
      <select id="f-wp"><option value="all">全部工件</option></select>
      <select id="f-status">
        <option value="all">全部状态</option>
        <option value="covered">完全覆盖</option>
        <option value="partially_covered">部分覆盖</option>
        <option value="unreachable">不可达</option>
      </select>
      <input id="f-q" type="text" placeholder="按 seam_id 或原因搜索...">
    </div>
    <div class="scroll">
      <table>
        <thead>
          <tr>
            <th>工艺序</th><th>焊缝 ID</th><th>工件</th><th>状态</th>
            <th>焊接可达 / 扫描可达</th><th>已覆 / 外露 / 总长 (m)</th><th>点数</th><th>分配站位</th><th>不可达主因</th>
          </tr>
        </thead>
        <tbody id="audit-tbody"></tbody>
      </table>
    </div>
  </div>
</div>

<script id="report-data" type="application/json">{json_blob}</script>
<script>
(function() {{
  const D = JSON.parse(document.getElementById('report-data').textContent);
  const M = D.metadata, V = M.verification, C = M.overall_coverage, T = M.mission_totals;
  document.getElementById('subtitle').textContent =
    `方案ID: ${{M.plan_id}} | 平台: ${{M.hardware.dog_model}} + ${{M.hardware.arm_model}} (整机 ${{M.hardware.whole_body_mass_kg}} kg) | 碰撞引擎: ${{M.collision_backend}} | 参与工件: ${{M.active_workpieces.join(', ')}}`;
  document.getElementById('verdict-box').innerHTML =
    `<span class="badge ${{V.all_gates_passed ? 'ok' : 'bad'}}">${{V.all_gates_passed ? '全部硬门禁通过' : '存在门禁异常'}}</span>`;

  const gates = [
    ['FK误差 ' + V.fk_max_pos_err_m + ' m', V.fk_max_pos_err_m < 1e-4],
    ['双向TF ' + V.tf_roundtrip_max_err_m + ' m', V.tf_roundtrip_max_err_m < 1e-6],
    ['碰撞数 ' + V.fcl_collisions + ' (最小 ' + V.global_min_fcl_mm + ' mm)', V.fcl_collisions === 0],
    ['越限数 ' + V.joint_limit_violations, V.joint_limit_violations === 0],
    ['失稳数 ' + V.com_unstable_count + ' (最小 ' + V.global_min_tip_angle_deg + '°)', V.com_unstable_count === 0],
    ['扫描FOV ' + V.scan_fov_valid_rate_pct + '%', V.scan_fov_valid_rate_pct >= 99.9 || !M.planning_params.fov_hard_constraint],
  ];
  document.getElementById('gate-strip').innerHTML = gates.map(
    ([txt, ok]) => `<span class="badge ${{ok ? 'ok' : 'bad'}}">${{ok ? '✓ ' : '✗ '}}${{txt}}</span>`
  ).join('');

  const kpis = [
    ['外露可接近 · 长度覆盖率', C.exposed_accessible.len_pct + '%', `${{C.exposed_accessible.covered_len_m.toFixed(3)}} / ${{C.exposed_accessible.total_len_m.toFixed(3)}} m (${{C.exposed_accessible.covered_pts}}/${{C.exposed_accessible.total_pts}} 点)`],
    ['外露可接近 · 整缝覆盖率', C.exposed_accessible.full_seam_pct + '%', `${{C.exposed_accessible.full_seams}} / ${{C.exposed_accessible.total_seams}} 条外露焊缝`],
    ['全量标注 · 长度覆盖率', C.all_annotated.len_pct + '%', `${{C.all_annotated.covered_len_m.toFixed(3)}} / ${{C.all_annotated.total_len_m.toFixed(3)}} m`],
    ['全量标注 · 整缝覆盖率', C.all_annotated.full_seam_pct + '%', `${{C.all_annotated.full_seams}} / ${{C.all_annotated.total_seams}} 条全部焊缝`],
    ['三阶段规模汇总', `${{T.weld_stations}} 站 / ${{T.capture_viewpoints||0}} 采集点 / ${{T.weld_tasks||T.scan_tasks}} 焊段`, `转移 ${{T.total_transit_distance_m}} m · 采集 ${{T.total_capture_duration_sec||0}} s · 焊接 ${{T.total_weld_duration_sec||0}} s`],
    ['采集参数 n / 焊接步距', `n = ${{M.planning_params.capture_num_viewpoints||4}} 点/站`, `平均覆盖 ${{T.mean_capture_coverage_pct||0}}% · 焊轨步距 ${{((M.planning_params.weld_step_m||0.01)*1000).toFixed(0)}} mm`],
  ];
  document.getElementById('kpi-cards').innerHTML = kpis.map(([t, v, s]) =>
    `<div class="card"><div class="kpi-title">${{t}}</div><div class="kpi-val">${{v}}</div><div class="kpi-sub">${{s}}</div></div>`
  ).join('');

  // 分工件覆盖与作业汇总表
  document.getElementById('wp-summary-tbody').innerHTML = M.active_workpieces.map((wid, idx) => {{
    const w = D.workpieces[wid];
    if (!w) return '';
    const wc = w.coverage;
    const ub = w.unreachable_breakdown || {{}};
    const topR = Object.entries(ub).filter(([, v]) => v.len_m > 0 || v.seams > 0).sort((a, b) => b[1].len_m - a[1].len_m)[0];
    const topStr = topR ? `${{topR[1].label_zh}} (${{topR[1].len_m.toFixed(2)}}m)` : '无不可达';
    return `<tr>
      <td>#${{idx + 1}}</td><td><b>${{w.workpiece_id}}</b></td><td>${{w.label}}</td>
      <td>${{w.station_count}} 站 / ${{w.capture_viewpoint_count||0}} 采 / ${{w.weld_task_count||w.scan_task_count}} 焊</td>
      <td><b>${{wc.exposed_accessible.len_pct}}%</b> (${{wc.exposed_accessible.covered_len_m.toFixed(2)}}/${{wc.exposed_accessible.total_len_m.toFixed(2)}}m)</td>
      <td>${{wc.exposed_accessible.full_seam_pct}}% (${{wc.exposed_accessible.full_seams}}/${{wc.exposed_accessible.total_seams}})</td>
      <td>${{wc.all_annotated.len_pct}}% (${{wc.all_annotated.covered_len_m.toFixed(2)}}/${{wc.all_annotated.total_len_m.toFixed(2)}}m)</td>
      <td>${{wc.all_annotated.full_seam_pct}}% (${{wc.all_annotated.full_seams}}/${{wc.all_annotated.total_seams}})</td>
      <td>${{topStr}}</td>
    </tr>`;
  }}).join('');

  // 7 类原因柱图
  const rColors = {{
    placement_or_self_occluded: '#64748b', weld_ik_or_reach_fail: '#f97316',
    scan_ik_or_reach_fail: '#eab308', fcl_collision: '#ef4444',
    camera_fov_occluded: '#e879f9', com_unstable: '#f43f5e', process_or_min_seg: '#38bdf8'
  }};
  const rEntries = Object.entries(M.overall_unreachable_breakdown);
  const maxLen = Math.max(0.01, ...rEntries.map(([,v]) => v.len_m));
  document.getElementById('reason-bars').innerHTML = rEntries.map(([k, v]) => `
    <div class="bar-row">
      <div class="bar-lbl">${{v.label_zh}}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${{(100*v.len_m/maxLen).toFixed(1)}}%;background:${{rColors[k]||'#38bdf8'}}"></div></div>
      <div class="bar-num">${{v.seams}}缝 · ${{v.len_m.toFixed(2)}}m</div>
    </div>`).join('');

  const stEntries = Object.entries(T.stance_breakdown || {{}});
  const maxSt = Math.max(1, ...stEntries.map(([,v]) => v));
  document.getElementById('stance-bars').innerHTML = stEntries.length ? stEntries.map(([k, v]) => `
    <div class="bar-row">
      <div class="bar-lbl">${{k}}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${{(100*v/maxSt).toFixed(1)}}%;background:#22c55e"></div></div>
      <div class="bar-num">${{v}} 站</div>
    </div>`).join('') : '<div class="sub">无站位</div>';

  // 2D SVG 平面图（严格按 4x4 矩阵投影工件真实旋转轮廓）
  const svg = document.getElementById('floor-svg');
  const wpCorners2D = (w) => {{
    const mat = w.T_map_workpiece.matrix_4x4;
    const b0 = w.bbox_min_wp_m, b1 = w.bbox_max_wp_m;
    const loc = [[b0[0], b0[1]], [b1[0], b0[1]], [b1[0], b1[1]], [b0[0], b1[1]]];
    return loc.map(([lx, ly]) => [
      mat[0][0]*lx + mat[0][1]*ly + mat[0][3],
      mat[1][0]*lx + mat[1][1]*ly + mat[1][3],
    ]);
  }};
  const xs = [D.start_pose_map_xyyaw[0]], ys = [D.start_pose_map_xyyaw[1]];
  Object.values(D.workpieces).forEach(w => {{
    wpCorners2D(w).forEach(([wx, wy]) => {{ xs.push(wx); ys.push(wy); }});
  }});
  D.weld_stations.forEach(s => {{
    xs.push(s.dog_pose_map_xyyaw[0]); ys.push(s.dog_pose_map_xyyaw[1]);
    (s.transit_from_prev_map_xy||[]).forEach(p => {{ xs.push(p[0]); ys.push(p[1]); }});
  }});
  const minX = Math.min(...xs) - 0.8, maxX = Math.max(...xs) + 0.8;
  const minY = Math.min(...ys) - 0.8, maxY = Math.max(...ys) + 0.8;
  const sc = Math.min(740 / Math.max(1, maxX - minX), 310 / Math.max(1, maxY - minY));
  const ox = 400 - 0.5 * (minX + maxX) * sc, oy = 180 + 0.5 * (minY + maxY) * sc;
  const px = x => (ox + x * sc).toFixed(1), py = y => (oy - y * sc).toFixed(1);
  let g = '';
  Object.values(D.workpieces).forEach(w => {{
    const pts2 = wpCorners2D(w);
    const polyStr = pts2.map(([wx, wy]) => `${{px(wx)}},${{py(wy)}}`).join(' ');
    const cx = pts2.reduce((a, p) => a + p[0], 0) / 4;
    const cy = pts2.reduce((a, p) => a + p[1], 0) / 4;
    g += `<polygon points="${{polyStr}}" fill="rgba(56,189,248,.16)" stroke="#38bdf8" stroke-width="2"/>`;
    g += `<text x="${{px(cx)}}" y="${{py(cy)}}" fill="#bae6fd" font-size="12" text-anchor="middle">${{w.workpiece_id}}</text>`;
  }});
  D.weld_stations.forEach(s => {{
    const pts = (s.transit_from_prev_map_xy||[]).map(p => `${{px(p[0])}},${{py(p[1])}}`).join(' ');
    if (pts) g += `<polyline points="${{pts}}" fill="none" stroke="#f59e0b" stroke-width="2" stroke-dasharray="4,3"/>`;
  }});
  g += `<circle cx="${{px(D.start_pose_map_xyyaw[0])}}" cy="${{py(D.start_pose_map_xyyaw[1])}}" r="6" fill="#22c55e"/>`;
  D.weld_stations.forEach(s => {{
    const [sx, sy] = s.dog_pose_map_xyyaw;
    g += `<circle cx="${{px(sx)}}" cy="${{py(sy)}}" r="9" fill="#f97316" stroke="#fff" stroke-width="1.5"/>`;
    g += `<text x="${{px(sx)}}" y="${{(+py(sy)+4).toFixed(1)}}" fill="#fff" font-size="10" font-weight="700" text-anchor="middle">${{s.exec_order}}</text>`;
  }});
  svg.innerHTML = g;

  // 站位表
  document.getElementById('station-tbody').innerHTML = D.weld_stations.map(s => {{
    const p = s.dog_pose_wp_xyyaw;
    const tasks = (s.weld_tasks && s.weld_tasks.length) ? s.weld_tasks : (s.scan_tasks || []);
    const tStr = tasks.map(t => `#${{t.weld_order}} ${{t.seam_id}} (${{t.num_waypoints}}点)`).join('<br>');
    const cs = s.capture_summary || {{}};
    const capStr = cs.planned_n ? `${{cs.planned_n}}/${{cs.requested_n}} 点 · 覆 ${{cs.cumulative_coverage_pct}}% · 特征 ${{cs.mean_feature_score}}` : '—';
    const stCls = s.stability.status === 'STABLE' ? 'ok' : (s.stability.status === 'WARN' ? 'warn' : 'bad');
    return `<tr>
      <td>${{s.exec_order}}</td><td><b>${{s.station_id}}</b></td><td>${{s.workpiece_id}}</td>
      <td>(${{p[0].toFixed(3)}}, ${{p[1].toFixed(3)}}, ${{(p[2]*57.2958).toFixed(1)}}°)</td>
      <td>${{s.stance}} (${{s.stance_zh}})</td>
      <td><span class="badge ${{stCls}}">${{s.stability.min_tip_angle_deg}}° / ${{(s.stability.min_margin_m*1000).toFixed(0)}}mm</span></td>
      <td>${{s.min_fcl_clearance_mm}} mm</td><td>${{capStr}}</td><td>${{tStr}}</td>
    </tr>`;
  }}).join('');

  // 焊缝筛选表
  const fWp = document.getElementById('f-wp'), fSt = document.getElementById('f-status'), fQ = document.getElementById('f-q');
  Object.keys(D.workpieces).forEach(w => {{ const o = document.createElement('option'); o.value = w; o.textContent = w; fWp.appendChild(o); }});
  function renderAudit() {{
    const w = fWp.value, st = fSt.value, q = fQ.value.trim().toLowerCase();
    const rows = D.reachability_audit.filter(a =>
      (w === 'all' || a.workpiece_id === w) &&
      (st === 'all' || a.status === st) &&
      (!q || a.seam_id.toLowerCase().includes(q) || a.primary_unreachable_reason_zh.toLowerCase().includes(q))
    );
    document.getElementById('audit-tbody').innerHTML = rows.map(a => {{
      const cls = a.status === 'covered' ? 'ok' : (a.status === 'partially_covered' ? 'warn' : 'bad');
      const txt = a.status === 'covered' ? '完全覆盖' : (a.status === 'partially_covered' ? '部分覆盖' : '不可达');
      return `<tr>
        <td>#${{a.weld_order}}</td><td>${{a.seam_id}}</td><td>${{a.workpiece_id}}</td>
        <td><span class="badge ${{cls}}">${{txt}}</span></td>
        <td>${{a.weld_reachable ? '焊✓' : '焊✗'}} / ${{a.scan_reachable ? '扫✓' : '扫✗'}}</td>
        <td>${{a.covered_len_m.toFixed(3)}} / ${{a.exposed_len_m.toFixed(3)}} / ${{a.total_len_m.toFixed(3)}}</td>
        <td>${{a.covered_pts}}/${{a.exposed_pts}}/${{a.total_pts}}</td>
        <td>${{a.assigned_station_ids.join(', ') || '—'}}</td>
        <td>${{a.primary_unreachable_reason_zh}}</td>
      </tr>`;
    }}).join('');
  }}
  fWp.onchange = fSt.onchange = fQ.oninput = renderAudit;
  renderAudit();
}})();
</script>
</body>
</html>
"""
