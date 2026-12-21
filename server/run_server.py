"""
================================================================================
文件：server/run_server.py
用途：FastAPI 后端服务 CLI 启动入口，并支持 --generate-baseline 一键生成预置全精度
      双工件基线任务包 configs/default_mission_plan_zu7.json。
运行示例：
  # 生成预置全精度基线（建议在含原生 C++ python-fcl 的 Linux / WSL2 环境运行）
  python -m server.run_server --generate-baseline

  # 启动无头规划后端服务
  python -m server.run_server --host 127.0.0.1 --port 8000
================================================================================
"""
import argparse
import json
import os
import sys

# Windows Conda 未显式 activate 直接拉起子进程时，自动补齐 Library\bin DLL 搜索路径
if sys.platform == 'win32':
    _conda_lib = os.path.join(sys.prefix, 'Library', 'bin')
    if os.path.isdir(_conda_lib):
        os.environ['PATH'] = _conda_lib + os.pathsep + os.environ.get('PATH', '')
        if hasattr(os, 'add_dll_directory'):
            os.add_dll_directory(_conda_lib)

import uvicorn

# 确保以脚本或模块方式启动时均可正确解析包根目录
APP_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), '..'))
if APP_ROOT not in sys.path:
    sys.path.insert(0, APP_ROOT)

from core.config_loader import load_app_config, resolve_app_path  # noqa: E402
from core.pipeline import run_mission_pipeline  # noqa: E402
from shared.config_models import ReplanRequest  # noqa: E402
from shared.enums import PlannerQuality  # noqa: E402
from server.main import create_app  # noqa: E402


def generate_baseline(out_path: str, quality: str = 'full_precision', workpieces=None) -> int:
    """运行离线规划管线并将强类型校验通过的任务包写出至 out_path。"""
    cfg = load_app_config(app_root=APP_ROOT)
    req = ReplanRequest(
        active_workpieces=workpieces,
        quality=PlannerQuality(quality),
        note='默认全精度双工件基线（Q2B + JAKA Zu7 + IL-PF170 精配准扫描）',
    )

    def _cb(pct: float, stage: str, msg: str) -> None:
        print(f'[{pct:5.1f}%] ({stage}) {msg}', flush=True)

    plan = run_mission_pipeline(base_cfg=cfg, req=req, plan_id='plan_zu7_default_baseline', progress_cb=_cb)
    out_abs = resolve_app_path(out_path, APP_ROOT)
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    with open(out_abs, 'w', encoding='utf-8') as f:
        json.dump(plan.model_dump(mode='json'), f, ensure_ascii=False, indent=2)

    v = plan.metadata.verification
    c = plan.metadata.overall_coverage
    t = plan.metadata.mission_totals
    print('=' * 76)
    print(f'  基线导出成功: {out_abs} ({os.path.getsize(out_abs) / 1024.0:.1f} KB)')
    print(f'  碰撞引擎    : {plan.metadata.collision_backend}')
    print(f'  参与工件    : {plan.metadata.active_workpieces}')
    print(f'  焊接站位    : {t["weld_stations"]} 站 | 扫描任务: {t["scan_tasks"]} 段 | 转移总长: {t["total_transit_distance_m"]} m')
    print(f'  全量覆盖率  : 整缝 {c.all_annotated.full_seams}/{c.all_annotated.total_seams} ({c.all_annotated.full_seam_pct}%) | '
          f'长度 {c.all_annotated.covered_len_m:.3f}/{c.all_annotated.total_len_m:.3f} m ({c.all_annotated.len_pct}%)')
    print(f'  外露覆盖率  : 整缝 {c.exposed_accessible.full_seams}/{c.exposed_accessible.total_seams} ({c.exposed_accessible.full_seam_pct}%) | '
          f'长度 {c.exposed_accessible.covered_len_m:.3f}/{c.exposed_accessible.total_len_m:.3f} m ({c.exposed_accessible.len_pct}%)')
    print(f'  硬门禁自检  : FK={v["fk_max_pos_err_m"]}m, TF={v["tf_roundtrip_max_err_m"]}m, '
          f'FCL_col={v["fcl_collisions"]} (min {v["global_min_fcl_mm"]}mm), '
          f'CoM_fail={v["com_unstable_count"]} (min {v["global_min_tip_angle_deg"]}°), '
          f'FOV={v["scan_fov_valid_rate_pct"]}% -> ALL_GATES={v["all_gates_passed"]}')
    print('=' * 76)
    return 0 if v['all_gates_passed'] else 2


def main() -> None:
    ap = argparse.ArgumentParser(description='weld_planner_app FastAPI 无头后端启动器')
    ap.add_argument('--host', default='127.0.0.1', help='监听地址（服务器推荐 127.0.0.1 配合 SSH 端口转发）')
    ap.add_argument('--port', type=int, default=8000, help='监听端口')
    ap.add_argument('--plan-cache', default='configs/default_mission_plan_zu7.json', help='预置基线任务包路径')
    ap.add_argument('--generate-baseline', action='store_true', help='运行离线规划生成预置基线后退出')
    ap.add_argument('--quality', choices=['full_precision', 'fast_preview'], default='full_precision')
    ap.add_argument('--workpieces', nargs='*', default=None, help='可选指定单/多工件列表')
    args = ap.parse_args()

    if args.generate_baseline:
        sys.exit(generate_baseline(args.plan_cache, quality=args.quality, workpieces=args.workpieces))

    app = create_app(app_root=APP_ROOT, plan_cache_path=args.plan_cache)
    uvicorn.run(app, host=args.host, port=args.port, log_level='info')


if __name__ == '__main__':
    main()
