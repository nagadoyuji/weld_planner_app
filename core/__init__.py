"""
================================================================================
包：core
层级：纯 Python 无头离线规划内核（零 ROS 2 / FastAPI / PySide6 依赖）
用途：封装 Zu7 运动学、Q2B 13 连杆五档站姿与 84.6 kg 整机 3D 质心稳定、
      17 部件 C++ FCL 与内部自碰撞防线、IL-PF170 FOV 遮挡、单/多工件双重可达性
      选站、焊缝顺序编排、10 mm 等弧长精配准扫描规划与 HTML 报告导出。
================================================================================
"""
import os
import sys

# Windows Conda 未显式 activate 时自动补齐 Library\bin 以加载 OpenBLAS/VTK DLL
if sys.platform == 'win32':
    _conda_lib = os.path.join(sys.prefix, 'Library', 'bin')
    if os.path.isdir(_conda_lib):
        os.environ['PATH'] = _conda_lib + os.pathsep + os.environ.get('PATH', '')
        if hasattr(os, 'add_dll_directory'):
            os.add_dll_directory(_conda_lib)
