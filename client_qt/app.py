"""
================================================================================
文件：client_qt/app.py
用途：PySide6 + PyVista Qt 本地桌面客户端启动入口。
运行方式：
  # 方式 1：连接远程服务器（配合 SSH 端口转发）
  python -m client_qt.app --server-url http://127.0.0.1:18000

  # 方式 2：一键本地后端直连模式（无网离线甲方演示）
  python -m client_qt.app --local

  # 方式 3：自动化 GUI 冒烟验证（拉起本地后端、加载方案、触发单缝扫描预览后自动退出）
  python -m client_qt.app --local --smoke-test
================================================================================
"""
import argparse
import os
import sys

# Windows Conda 未显式 activate 直接调用 python.exe 时，自动补齐 Library\bin DLL 搜索路径
if sys.platform == 'win32':
    _conda_lib = os.path.join(sys.prefix, 'Library', 'bin')
    if os.path.isdir(_conda_lib):
        os.environ['PATH'] = _conda_lib + os.pathsep + os.environ.get('PATH', '')
        if hasattr(os, 'add_dll_directory'):
            os.add_dll_directory(_conda_lib)

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

APP_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), '..'))
if APP_ROOT not in sys.path:
    sys.path.insert(0, APP_ROOT)

from client_qt.main_window import MainWindow  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description='移动焊接机器人离线全局规划与精配准扫描 Qt 客户端')
    ap.add_argument('--server-url', default=None, help='远程无头规划服务器 URL（如 http://127.0.0.1:18000）')
    ap.add_argument('--local', action='store_true', help='启动一键本地后端直连模式')
    ap.add_argument('--smoke-test', action='store_true', help='自动化端到端 GUI 冒烟验证后自动退出')
    args = ap.parse_args()

    app = QApplication(sys.argv)
    app.setApplicationName('WeldPlannerApp')
    win = MainWindow(initial_url=args.server_url, auto_local=args.local)
    win.show()

    if args.smoke_test:
        state = {'tries': 0}

        def _run_smoke() -> None:
            if win.current_plan is None:
                state['tries'] += 1
                if state['tries'] < 40:
                    QTimer.singleShot(500, _run_smoke)
                    return
                print('QT_SMOKE_FAIL: 等待本地后端加载方案超时', flush=True)
                win.close()
                app.exit(2)
                return

            ok = False
            msg = ''
            try:
                covered = next((a.seam_id for a in win.current_plan.reachability_audit if a.status.value != 'unreachable'), None)
                assert covered is not None, '无可达焊缝可供预览'
                win.preview_single_seam_scan(covered)
                assert len(win.frames) >= 10, '单缝扫描预览帧数不足'
                win._render_frame(len(win.frames) // 2)
                win.switch_to_full_mission(auto_play=False)
                assert len(win.frames) >= 20, '全流程帧数不足'
                ok = True
                msg = (
                    f"QT_SMOKE_PASS: plan={win.current_plan.metadata.plan_id}, "
                    f"stations={len(win.current_plan.weld_stations)}, "
                    f"preview_seam={covered}, full_frames={len(win.frames)}"
                )
            except Exception as exc:
                ok = False
                msg = f'QT_SMOKE_FAIL: {exc}'
            print(msg, flush=True)
            win.close()
            app.exit(0 if ok else 2)

        QTimer.singleShot(1200, _run_smoke)

    code = app.exec()
    sys.exit(code)


if __name__ == '__main__':
    main()
