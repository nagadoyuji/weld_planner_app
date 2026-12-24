"""
================================================================================
文件：client_qt/main_window.py
用途：移动焊接机器人离线全局规划与精配准扫描 Qt 桌面主窗口。
布局：
  - 顶部工具栏：远程服务器 URL / 连接 / 一键本地后端直连 / 后端引擎状态徽章 /
                3D 视角快捷按钮 / 导出 JSON 与 HTML 报告；
  - 左侧面板：焊缝列表与工艺顺序编排（置顶/上移/下移/应用顺序）+ 站位与扫描任务树；
  - 中央视窗：PyVista / VTK 本地 GPU 3D 渲染视窗；
  - 右侧面板：三色整机重心稳定仪表与实时扫描遥测 / 双口径覆盖对比 / 单多工件调参重算；
  - 底部控制栏：播放/暂停/复位、全流程与单缝预览模式切换、倍速、帧进度滑块与后端重算进度条。
================================================================================
"""
import os
from typing import Any, Dict, List, Optional

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSplitter,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from core.config_loader import APP_ROOT, load_app_config
from shared.config_models import (
    EnvironmentObstacleCreateBox,
    EnvironmentObstacleTransformUpdate,
    HardwareTransformUpdate,
    ReplanRequest,
    SeamOrderUpdateRequest,
    WorkpieceTransformUpdate,
)
from shared.enums import PlannerQuality
from shared.mission_models import MissionPlan
from .animation_engine import FrameState, MissionAnimationBuilder
from .api_client import JobPollWorker, LocalServerLauncher, PlannerApiClient
from .scene_renderer import WeldSceneWidget
from .widgets_panels import LeftNavigatorPanel, RightInspectorPanel

DARK_QSS = """
QMainWindow, QWidget { background-color: #0f172a; color: #f1f5f9; font-family: "Microsoft YaHei", "PingFang SC", sans-serif; font-size: 12px; }
QToolBar { background-color: #1e293b; border-bottom: 1px solid #334155; spacing: 6px; padding: 4px 8px; }
QGroupBox { border: 1px solid #334155; border-radius: 6px; margin-top: 8px; padding-top: 10px; font-weight: 600; color: #cbd5e1; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }

/* 按钮悬停 / 按下 / 选中反馈 */
QPushButton { background-color: #1e293b; border: 1px solid #475569; border-radius: 5px; padding: 5px 10px; color: #e2e8f0; }
QPushButton:hover { background-color: #2b4162; border: 1px solid #38bdf8; color: #ffffff; }
QPushButton:pressed { background-color: #0369a1; border: 1px solid #7dd3fc; padding-top: 6px; padding-bottom: 4px; color: #ffffff; }
QPushButton:checked { background-color: #0284c7; border: 1px solid #7dd3fc; color: #ffffff; font-weight: 700; }
QPushButton#primaryBtn { background-color: #0284c7; border: 1px solid #38bdf8; color: #ffffff; font-weight: 700; }
QPushButton#primaryBtn:hover { background-color: #0ea5e9; border: 1px solid #bae6fd; }
QPushButton#primaryBtn:pressed { background-color: #0369a1; border: 1px solid #e0f2fe; padding-top: 6px; padding-bottom: 4px; }
QPushButton#accentBtn { background-color: #ea580c; border: 1px solid #fb923c; color: #ffffff; font-weight: 700; }
QPushButton#accentBtn:hover { background-color: #f97316; border: 1px solid #fed7aa; }
QPushButton#accentBtn:pressed { background-color: #c2410c; border: 1px solid #ffedd5; padding-top: 6px; padding-bottom: 4px; }

/* 输入框与下拉选择器悬停/聚焦反馈 */
QLineEdit, QComboBox, QDoubleSpinBox, QSpinBox { background-color: #0b1220; border: 1px solid #334155; border-radius: 4px; padding: 4px 6px; color: #f8fafc; }
QLineEdit:focus, QComboBox:hover, QComboBox:focus, QDoubleSpinBox:hover, QSpinBox:hover { border: 1px solid #38bdf8; background-color: #132038; }
QComboBox QAbstractItemView { background-color: #0f172a; border: 1px solid #38bdf8; color: #f1f5f9; selection-background-color: #2563eb; selection-color: #ffffff; outline: 0; }
QComboBox QAbstractItemView::item { padding: 6px 8px; }
QComboBox QAbstractItemView::item:hover { background-color: #1e3a5f; color: #ffffff; }

/* 焊缝与工件表格/树形列表：高对比悬停高亮 + 电光蓝点击选中（失焦仍保持高亮） */
QTableWidget, QTreeWidget {
    background-color: #0b1220;
    border: 1px solid #334155;
    border-radius: 4px;
    alternate-background-color: #101b2e;
    gridline-color: #1e293b;
    selection-background-color: #2563eb;
    selection-color: #ffffff;
    outline: 0;
}
QTableWidget::item, QTreeWidget::item {
    padding: 4px 6px;
    border-bottom: 1px solid #162235;
}
QTableWidget::item:hover, QTreeWidget::item:hover {
    background-color: #1e3a5f;
    color: #ffffff;
    border-top: 1px solid #38bdf8;
    border-bottom: 1px solid #38bdf8;
}
QTableWidget::item:selected, QTableWidget::item:selected:!active,
QTreeWidget::item:selected, QTreeWidget::item:selected:!active {
    background-color: #2563eb;
    color: #ffffff;
    font-weight: 700;
    border-top: 1px solid #7dd3fc;
    border-bottom: 1px solid #7dd3fc;
}
QTableWidget::item:selected:hover, QTreeWidget::item:selected:hover {
    background-color: #3b82f6;
    color: #ffffff;
    border-top: 1px solid #bae6fd;
    border-bottom: 1px solid #bae6fd;
}

/* 工件多选勾选框：胶囊式悬停、按下与勾选高亮 */
QCheckBox {
    spacing: 8px;
    padding: 5px 8px;
    border-radius: 5px;
    border: 1px solid transparent;
    color: #e2e8f0;
}
QCheckBox:hover {
    background-color: #1e3a5f;
    border: 1px solid #38bdf8;
    color: #ffffff;
}
QCheckBox:pressed {
    background-color: #1d4ed8;
    border: 1px solid #7dd3fc;
}
QCheckBox:checked {
    background-color: #172554;
    border: 1px solid #2563eb;
    color: #f8fafc;
    font-weight: 600;
}
QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border-radius: 4px;
    border: 2px solid #64748b;
    background-color: #0b1220;
}
QCheckBox::indicator:hover {
    border-color: #38bdf8;
    background-color: #1e3a5f;
}
QCheckBox::indicator:checked {
    background-color: #0ea5e9;
    border-color: #7dd3fc;
}

QHeaderView::section { background-color: #1e293b; color: #cbd5e1; font-weight: 600; border: 1px solid #334155; padding: 5px 4px; }
QTabWidget::pane { border: 1px solid #334155; border-radius: 4px; }
QTabBar::tab { background-color: #1e293b; color: #94a3b8; padding: 6px 12px; border-top-left-radius: 4px; border-top-right-radius: 4px; }
QTabBar::tab:hover { background-color: #283c59; color: #f8fafc; }
QTabBar::tab:selected { background-color: #0f172a; color: #38bdf8; font-weight: 700; border-bottom: 2px solid #38bdf8; }
QProgressBar { background-color: #0b1220; border: 1px solid #334155; border-radius: 4px; text-align: center; color: #f8fafc; }
QProgressBar::chunk { background-color: #0ea5e9; border-radius: 3px; }
"""


class MainWindow(QMainWindow):
    """C/S 离线全局规划与精配准扫描 Qt 桌面主窗体。"""

    def __init__(self, initial_url: Optional[str] = None, auto_local: bool = False):
        super().__init__()
        self.setWindowTitle('移动焊接机器人三阶段离线规划系统（Q2B + JAKA Zu7：导航 → 采集 → 焊接）')
        self.resize(1520, 920)
        self.setStyleSheet(DARK_QSS)

        self.app_root = APP_ROOT
        self.local_cfg = load_app_config(app_root=self.app_root)
        self.local_launcher = LocalServerLauncher(self.app_root)
        self.api: Optional[PlannerApiClient] = None
        self.poll_worker: Optional[JobPollWorker] = None

        self.current_plan: Optional[MissionPlan] = None
        self.baseline_plan_id: Optional[str] = None
        self.anim_builder: Optional[MissionAnimationBuilder] = None
        self.frames: List[FrameState] = []
        self.cur_frame_idx: int = 0
        self.playback_mode: str = 'full_mission'  # 'full_mission' | 'single_seam_scan'
        self.is_playing: bool = False
        self.speed_mult: float = 1.0

        self._build_toolbar()
        self._build_body()
        self._build_playback_bar()

        self.play_timer = QTimer(self)
        self.play_timer.setInterval(40)
        self.play_timer.timeout.connect(self._on_tick)

        # 启动后自动建立连接（优先远程 URL 或一键本地直连）
        if initial_url:
            self.ed_server_url.setText(initial_url)
            QTimer.singleShot(150, self._connect_remote)
        elif auto_local:
            QTimer.singleShot(150, self._connect_local_mode)
        else:
            self.ed_server_url.setText('http://127.0.0.1:8000')
            QTimer.singleShot(150, self._auto_connect_on_boot)

    # --------------------------------------------------------------------------
    # UI 装配
    # --------------------------------------------------------------------------

    def _build_toolbar(self) -> None:
        tb = QToolBar('主工具栏')
        tb.setMovable(False)
        self.addToolBar(tb)

        tb.addWidget(QLabel(' 后端地址: '))
        self.ed_server_url = QLineEdit('http://127.0.0.1:8000')
        self.ed_server_url.setFixedWidth(220)
        tb.addWidget(self.ed_server_url)

        self.btn_connect = QPushButton('连接远程')
        self.btn_local = QPushButton('一键本地直连')
        self.btn_local.setObjectName('primaryBtn')
        tb.addWidget(self.btn_connect)
        tb.addWidget(self.btn_local)

        self.lbl_conn_status = QLabel(' ● 未连接 ')
        self.lbl_conn_status.setStyleSheet('color:#fbbf24; font-weight:700; padding:0 8px;')
        tb.addWidget(self.lbl_conn_status)
        tb.addSeparator()

        self.btn_view_iso = QPushButton('全景视角')
        self.btn_view_top = QPushButton('俯视路线')
        self.btn_toggle_seam_lbl = QPushButton('焊缝编号: 开')
        self.btn_toggle_seam_lbl.setCheckable(True)
        self.btn_toggle_seam_lbl.setChecked(True)
        self.btn_open_assets = QPushButton('导入 / 调位 CAD')
        self.btn_open_assets.setObjectName('accentBtn')
        tb.addWidget(self.btn_view_iso)
        tb.addWidget(self.btn_view_top)
        tb.addWidget(self.btn_toggle_seam_lbl)
        tb.addWidget(self.btn_open_assets)
        tb.addSeparator()

        self.btn_exp_json = QPushButton('导出任务包 JSON')
        self.btn_exp_html = QPushButton('导出甲方 HTML 报告')
        tb.addWidget(self.btn_exp_json)
        tb.addWidget(self.btn_exp_html)

        self.btn_connect.clicked.connect(self._connect_remote)
        self.btn_local.clicked.connect(self._connect_local_mode)
        self.btn_exp_json.clicked.connect(self._export_json)
        self.btn_exp_html.clicked.connect(self._export_html)

    def _build_body(self) -> None:
        central = QWidget()
        root_lay = QVBoxLayout(central)
        root_lay.setContentsMargins(0, 0, 0, 0)
        root_lay.setSpacing(0)

        splitter = QSplitter(Qt.Horizontal)
        self.left_panel = LeftNavigatorPanel()
        self.left_panel.setMinimumWidth(330)
        self.left_panel.setMaximumWidth(460)

        self.scene_view = WeldSceneWidget()
        self.scene_view.setMinimumWidth(520)

        self.right_panel = RightInspectorPanel()
        self.right_panel.setMinimumWidth(340)
        self.right_panel.setMaximumWidth(470)

        splitter.addWidget(self.left_panel)
        splitter.addWidget(self.scene_view)
        splitter.addWidget(self.right_panel)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([360, 790, 370])

        root_lay.addWidget(splitter, 1)
        self._root_lay = root_lay
        self.setCentralWidget(central)

        # 连接面板与 3D 视窗联动信号
        self.btn_view_iso.clicked.connect(self.scene_view.reset_overview)
        self.btn_view_top.clicked.connect(self.scene_view.set_top_view)
        self.btn_toggle_seam_lbl.toggled.connect(self._on_toggle_seam_labels)
        self.scene_view.seam_picked.connect(self._on_seam_picked_3d)
        self.left_panel.seam_selected.connect(self._on_seam_selected_from_list)
        self.left_panel.focus_seam_requested.connect(self._on_focus_seam_requested)
        self.left_panel.preview_seam_requested.connect(self.preview_single_seam_scan)
        self.left_panel.full_mission_requested.connect(self.switch_to_full_mission)
        self.left_panel.station_selected.connect(self._on_station_selected)
        self.left_panel.apply_seam_order_requested.connect(self._on_apply_seam_order)
        self.right_panel.replan_submitted.connect(self._on_replan_submitted)
        self.btn_open_assets.clicked.connect(lambda: self.right_panel.tabs.setCurrentIndex(3))

        # 绑定动态工作区 CAD 上传、替换、多工件排序、实时碰撞预警与 6-DoF 调位信号
        wp_pan = self.right_panel.workspace_panel
        wp_pan.upload_cad_requested.connect(self._on_upload_cad)
        wp_pan.upload_seams_requested.connect(self._on_upload_seams)
        wp_pan.delete_workpiece_requested.connect(self._on_delete_workpiece)
        wp_pan.add_env_box_requested.connect(self._on_add_env_box)
        wp_pan.delete_env_requested.connect(self._on_delete_env)
        wp_pan.workpiece_preview_changed.connect(self.scene_view.update_workpiece_preview_pose)
        wp_pan.env_preview_changed.connect(self.scene_view.update_env_preview_pose)
        wp_pan.layout_warnings_changed.connect(self._on_layout_warnings_changed)
        wp_pan.workpiece_transform_commit.connect(self._on_commit_wp_transform)
        wp_pan.workpiece_order_commit.connect(self._on_reorder_workpieces)
        wp_pan.env_transform_commit.connect(self._on_commit_env_transform)
        wp_pan.hardware_transform_commit.connect(self._on_commit_hw_transform)
        wp_pan.quick_replan_requested.connect(self._on_workspace_quick_replan)
        wp_pan.reset_workspace_requested.connect(self._on_reset_workspace)

    def _build_playback_bar(self) -> None:
        bar = QWidget()
        bar.setStyleSheet('background-color:#1e293b; border-top:1px solid #334155;')
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(10, 6, 10, 6)
        lay.setSpacing(8)

        self.btn_play = QPushButton('▶ 播放')
        self.btn_play.setObjectName('primaryBtn')
        self.btn_reset = QPushButton('⏹ 复位')
        self.cb_speed = QComboBox()
        for lbl, mult in (('0.5x', 0.5), ('1.0x', 1.0), ('2.0x', 2.0), ('4.0x', 4.0)):
            self.cb_speed.addItem(lbl, mult)
        self.cb_speed.setCurrentIndex(1)

        self.lbl_mode_badge = QLabel(' 全流程回放 ')
        self.lbl_mode_badge.setStyleSheet('background:#0f172a; border:1px solid #38bdf8; color:#38bdf8; border-radius:4px; padding:3px 8px; font-weight:700;')

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.lbl_frame_info = QLabel('0 / 0')
        self.lbl_frame_info.setFixedWidth(95)

        self.pb_job = QProgressBar()
        self.pb_job.setFixedWidth(210)
        self.pb_job.setRange(0, 100)
        self.pb_job.setValue(0)
        self.pb_job.setFormat('服务端空闲')

        lay.addWidget(self.btn_play)
        lay.addWidget(self.btn_reset)
        lay.addWidget(self.cb_speed)
        lay.addWidget(self.lbl_mode_badge)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.lbl_frame_info)
        lay.addWidget(self.pb_job)
        self._root_lay.addWidget(bar)

        self.btn_play.clicked.connect(self._toggle_play)
        self.btn_reset.clicked.connect(self._reset_playback)
        self.cb_speed.currentIndexChanged.connect(self._on_speed_changed)
        self.slider.valueChanged.connect(self._on_slider_moved)

    # --------------------------------------------------------------------------
    # 连接管理（远程服务器 / 一键本地后端直连）
    # --------------------------------------------------------------------------

    def _auto_connect_on_boot(self) -> None:
        """默认启动时先探测 127.0.0.1:8000，若未运行则自动切换至一键本地直连模式。"""
        try:
            cli = PlannerApiClient(self.ed_server_url.text().strip(), timeout_sec=1.5)
            cli.health()
            self._connect_to_url(cli.base_url, is_local=False)
        except Exception:
            self._connect_local_mode()

    def _connect_remote(self) -> None:
        url = self.ed_server_url.text().strip()
        if not url:
            return
        self._connect_to_url(url, is_local=False)

    def _connect_local_mode(self) -> None:
        self.lbl_conn_status.setText(' ● 正在启动本地后端... ')
        try:
            url = self.local_launcher.start()
            self.ed_server_url.setText(url)
            self._connect_to_url(url, is_local=True)
        except Exception as exc:
            self.lbl_conn_status.setText(' ● 本地启动失败 ')
            QMessageBox.warning(self, '本地后端启动失败', str(exc))

    def _connect_to_url(self, url: str, is_local: bool) -> None:
        try:
            api = PlannerApiClient(url)
            health = api.health()
            cfg_def = api.get_default_config()
            ws_state = api.get_workspace_state()
            # 远程连接时按 SHA256 增量同步缺失资产（本地已有直接跳过）
            self._assets_cache_root = self.app_root if os.path.isdir(os.path.join(self.app_root, 'assets')) else os.path.join(self.app_root, '.asset_cache')
            api.sync_assets(self._assets_cache_root)

            self.api = api
            tag = '本地直连' if is_local else '远程服务'
            amode = health.get('asset_mode', 'local_real')
            self.lbl_conn_status.setText(f" ● 已连接({tag} · {health['collision_backend']} · {amode}) ")
            self.lbl_conn_status.setStyleSheet('color:#4ade80; font-weight:700; padding:0 8px;')
            self._sync_local_cfg_from_server(cfg_def)
            self.right_panel.load_default_config(cfg_def)
            self.right_panel.workspace_panel.load_workspace_state(ws_state)

            if health.get('current_plan_id'):
                plan = api.get_current_plan()
                if self.baseline_plan_id is None:
                    self.baseline_plan_id = plan.metadata.plan_id
                self.load_mission_plan(plan)
            else:
                self.scene_view.load_workspace_preview(self._assets_cache_root, ws_state, self.local_cfg)
                self.pb_job.setFormat('已加载场景预览，点击重算生成规划')
        except Exception as exc:
            self.lbl_conn_status.setText(' ● 连接失败 ')
            self.lbl_conn_status.setStyleSheet('color:#f87171; font-weight:700; padding:0 8px;')
            QMessageBox.warning(self, '连接规划后端失败', f'无法连接 {url}:\n{exc}')

    # --------------------------------------------------------------------------
    # 方案加载、全流程回放与单缝精配准扫描独立预览
    # --------------------------------------------------------------------------

    def _sync_local_cfg_from_server(self, cfg_def: Dict[str, Any]) -> None:
        """将服务端返回的动态硬件外参/网格目录/自定义 CAD 同步到本地动画运动学配置副本。"""
        cfg_use = load_app_config(app_root=self.app_root)
        cfg_use['robot']['dog_to_arm_xyz_m'] = list(cfg_def['robot']['dog_to_arm_xyz_m'])
        cfg_use['robot']['dog_to_arm_rpy_rad'] = list(cfg_def['robot']['dog_to_arm_rpy_rad'])
        cfg_use['arm_model']['real_total_mass_kg'] = float(cfg_def['arm_model']['real_total_mass_kg'])
        cfg_use['precision_scan']['scan_standoff_m'] = float(cfg_def['precision_scan']['scan_standoff_m'])
        if 'registration_capture' in cfg_def:
            cfg_use['registration_capture'] = dict(cfg_def['registration_capture'])
        if 'laser_sensor' in cfg_def:
            cfg_use['laser_sensor'] = dict(cfg_def['laser_sensor'])
        cfg_use['_hardware_mesh_dirs'] = dict(cfg_def.get('hardware_mesh_dirs', cfg_use.get('_hardware_mesh_dirs', {})))
        cfg_use['hardware_custom_cad'] = dict(cfg_def.get('hardware_custom_cad', cfg_use.get('hardware_custom_cad', {})))
        cfg_use['scene'] = dict(cfg_def['scene'])
        self.local_cfg = cfg_use

    def _refresh_after_workspace_change(self, ws_state: Dict[str, Any], status_msg: str) -> None:
        """工作区 CAD 上传/删除/调位后，同步新增资产并立即刷新 3D 视窗预览。"""
        if self.api is None:
            return
        cache_root = getattr(self, '_assets_cache_root', self.app_root)
        self.api.sync_assets(cache_root)
        cfg_def = self.api.get_default_config()
        self._sync_local_cfg_from_server(cfg_def)
        self.right_panel.load_default_config(cfg_def)
        self.right_panel.workspace_panel.load_workspace_state(ws_state)
        self.scene_view.load_workspace_preview(cache_root, ws_state, self.local_cfg)
        self.pb_job.setFormat(status_msg)

    def _on_upload_cad(self, category: str, file_path: str, item_id: str, label: str, unit_scale: float) -> None:
        if self.api is None:
            return
        try:
            res = self.api.upload_cad_file(category, file_path, item_id=item_id, label=label, unit_scale=unit_scale)
            self._refresh_after_workspace_change(res['workspace'], res.get('message', 'CAD 上传成功'))
            QMessageBox.information(self, 'CAD 导入成功', res.get('message', '已导入并刷新 3D 预览'))
        except Exception as exc:
            QMessageBox.warning(self, 'CAD 上传失败', str(exc))

    def _on_upload_seams(self, wid: str, file_path: str) -> None:
        if self.api is None:
            return
        try:
            res = self.api.upload_seams_file(wid, file_path)
            self._refresh_after_workspace_change(res['workspace'], res.get('message', '焊缝标注已更新'))
            QMessageBox.information(self, '焊缝导入成功', res.get('message', '已更新焊缝标注'))
        except Exception as exc:
            QMessageBox.warning(self, '焊缝上传失败', str(exc))

    def _on_delete_workpiece(self, wid: str) -> None:
        if self.api is None:
            return
        try:
            ws = self.api.delete_workpiece(wid)
            self._refresh_after_workspace_change(ws, f'已移除工件 {wid}')
        except Exception as exc:
            QMessageBox.warning(self, '删除工件失败', str(exc))

    def _on_add_env_box(self, req: EnvironmentObstacleCreateBox) -> None:
        if self.api is None:
            return
        try:
            ws = self.api.add_environment_box(req)
            self._refresh_after_workspace_change(ws, f'已添加障碍盒 {req.name}')
        except Exception as exc:
            QMessageBox.warning(self, '添加障碍失败', str(exc))

    def _on_delete_env(self, oid: str) -> None:
        if self.api is None:
            return
        try:
            ws = self.api.delete_environment_obstacle(oid)
            self._refresh_after_workspace_change(ws, f'已删除障碍 {oid}')
        except Exception as exc:
            QMessageBox.warning(self, '删除障碍失败', str(exc))

    def _on_toggle_seam_labels(self, checked: bool) -> None:
        self.btn_toggle_seam_lbl.setText('焊缝编号: 开' if checked else '焊缝编号: 关')
        self.scene_view.set_seam_labels_visible(checked)

    def _on_layout_warnings_changed(self, warnings: List[Dict[str, Any]], colliding_ids: List[str]) -> None:
        self.scene_view.set_colliding_workpieces(colliding_ids)

    def _on_reorder_workpieces(self, new_order: List[str]) -> None:
        if self.api is None:
            return
        try:
            ws = self.api.reorder_workpieces(new_order)
            self._refresh_after_workspace_change(ws, f"已调整多工件作业顺序: {' → '.join(ws.get('active_workpieces', []))}")
        except Exception as exc:
            QMessageBox.warning(self, '调整工件顺序失败', str(exc))

    def _on_commit_wp_transform(self, wid: str, upd: WorkpieceTransformUpdate) -> None:
        if self.api is None:
            return
        try:
            ws = self.api.update_workpiece_transform(wid, upd)
            self._refresh_after_workspace_change(ws, f'已保存工件 {wid} 6-DoF 位姿')
            err_msgs = [w['message'] for w in ws.get('layout_warnings', []) if w.get('severity') == 'error']
            if err_msgs:
                QMessageBox.warning(self, '多工件/障碍碰撞警告', '\n'.join(err_msgs))
        except Exception as exc:
            QMessageBox.warning(self, '保存工件位姿失败', str(exc))

    def _on_commit_env_transform(self, oid: str, upd: EnvironmentObstacleTransformUpdate) -> None:
        if self.api is None:
            return
        try:
            ws = self.api.update_environment_transform(oid, upd)
            self._refresh_after_workspace_change(ws, f'已保存障碍 {oid} 6-DoF 位姿')
        except Exception as exc:
            QMessageBox.warning(self, '保存障碍位姿失败', str(exc))

    def _on_commit_hw_transform(self, upd: HardwareTransformUpdate) -> None:
        if self.api is None:
            return
        try:
            ws = self.api.update_hardware_transform(upd)
            self._refresh_after_workspace_change(ws, '已应用硬件安装外参')
        except Exception as exc:
            QMessageBox.warning(self, '更新硬件外参失败', str(exc))

    def _on_workspace_quick_replan(self) -> None:
        if self.api is None:
            return
        ws = self.api.get_workspace_state()
        err_msgs = [w['message'] for w in ws.get('layout_warnings', []) if w.get('severity') == 'error']
        if err_msgs:
            ans = QMessageBox.warning(
                self,
                '多工件/障碍碰撞警告',
                '当前场景布局存在 3D 重叠碰撞：\n' + '\n'.join(err_msgs) + '\n\n仍要继续提交重算吗？',
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if ans != QMessageBox.Yes:
                return
        active = ws.get('active_workpieces') or [w['workpiece_id'] for w in ws.get('workpieces', []) if w.get('enabled', True)]
        mgn = self.right_panel.get_margin_params()
        req = ReplanRequest(
            active_workpieces=active,
            fov_hard_constraint=self.right_panel.chk_fov_hard.isChecked(),
            enabled_stances=list(self.right_panel.cb_stances.currentData()),
            capture_num_viewpoints=int(self.right_panel.sp_capture_n.value()),
            weld_step_m=round(float(self.right_panel.sp_weld_step_mm.value()) / 1000.0, 4),
            min_fcl_clearance_mm=mgn['min_fcl_clearance_mm'],
            min_tip_angle_deg=mgn['min_tip_angle_deg'],
            min_com_margin_m=mgn['min_com_margin_m'],
            min_limit_margin_deg=mgn['min_limit_margin_deg'],
            dog_safe_radius_m=mgn['dog_safe_radius_m'],
            quality=self.right_panel.cb_quality.currentData(),
            base_plan_id=self.current_plan.metadata.plan_id if self.current_plan else None,
            note=f'按自定义 CAD 与调整后布局重算 (n={int(self.right_panel.sp_capture_n.value())})',
        )
        self._on_replan_submitted(req)

    def _on_reset_workspace(self) -> None:
        if self.api is None:
            return
        try:
            ws = self.api.reset_workspace()
            self._refresh_after_workspace_change(ws, '已重置默认工作区')
        except Exception as exc:
            QMessageBox.warning(self, '重置工作区失败', str(exc))

    def load_mission_plan(self, plan: MissionPlan) -> None:
        self._pause()
        self.current_plan = plan
        cache_root = getattr(self, '_assets_cache_root', self.app_root)
        # 优先同步服务端当前硬件/上传 CAD 配置，再叠加当前方案工件位姿
        if self.api is not None:
            try:
                self._sync_local_cfg_from_server(self.api.get_default_config())
            except Exception:
                pass
        cfg_use = self.local_cfg
        for wid, wsum in plan.workpieces.items():
            if wid in cfg_use['scene']['workpieces']:
                cfg_use['scene']['workpieces'][wid]['T_map_workpiece']['xyz_m'] = list(wsum.T_map_workpiece.xyz_m)
                cfg_use['scene']['workpieces'][wid]['T_map_workpiece']['rpy_deg'] = list(wsum.T_map_workpiece.rpy_deg)
                cfg_use['scene']['workpieces'][wid]['scale'] = float(getattr(wsum, 'scale', 1.0))
        cfg_use['scene']['workpiece_order'] = list(plan.metadata.active_workpieces)
        self.local_cfg = cfg_use

        self.anim_builder = MissionAnimationBuilder(self.local_cfg, plan)
        self.left_panel.load_plan(plan)
        self.right_panel.load_plan(plan)
        self.scene_view.load_scene(cache_root, plan, self.anim_builder)
        self.switch_to_full_mission(auto_play=False)

    def switch_to_full_mission(self, auto_play: bool = False) -> None:
        if self.anim_builder is None:
            return
        self._pause()
        self.playback_mode = 'full_mission'
        self.frames = self.anim_builder.build_full_mission_frames()
        self.lbl_mode_badge.setText(' 全流程回放 ')
        self.lbl_mode_badge.setStyleSheet('background:#0f172a; border:1px solid #38bdf8; color:#38bdf8; border-radius:4px; padding:3px 8px; font-weight:700;')
        self._bind_frames(0)
        self.scene_view.reset_overview()
        if auto_play:
            self._play()

    def preview_single_seam_scan(self, seam_id: str) -> None:
        """选中焊缝 → 单独预览该焊缝所属站位、最佳站姿与机械臂 10 mm 连续精配准扫描。"""
        if self.current_plan is None or self.anim_builder is None:
            return
        self._on_seam_selected(seam_id)
        frames = self.anim_builder.build_single_seam_scan_frames(seam_id)
        if not frames:
            aud = next((a for a in self.current_plan.reachability_audit if a.seam_id == seam_id), None)
            reason = aud.primary_unreachable_reason_zh if aud else '不可达'
            QMessageBox.information(self, '该焊缝不可达', f'焊缝 {seam_id} 当前未分配扫描站位。\n主因：{reason}')
            return

        self._pause()
        self.playback_mode = 'single_seam_scan'
        self.frames = frames
        self.lbl_mode_badge.setText(f' 单缝预览（采集→焊接）: {seam_id} ')
        self.lbl_mode_badge.setStyleSheet('background:#431407; border:1px solid #f97316; color:#fdba74; border-radius:4px; padding:3px 8px; font-weight:700;')
        self._bind_frames(0)
        st_xy = (float(frames[0].dog6[0]), float(frames[0].dog6[1]))
        self.scene_view.focus_seam(seam_id, station_xy=st_xy)
        self._play()

    def _bind_frames(self, start_idx: int = 0) -> None:
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, len(self.frames) - 1))
        self.slider.setValue(start_idx)
        self.slider.blockSignals(False)
        self._render_frame(start_idx)

    def _render_frame(self, idx: int) -> None:
        if not self.frames or self.anim_builder is None:
            return
        idx = max(0, min(len(self.frames) - 1, int(idx)))
        self.cur_frame_idx = idx
        fr = self.frames[idx]
        kin_res = self.anim_builder.evaluate_frame_kinematics_and_com(fr)
        self.scene_view.apply_frame(fr, kin_res)
        self.right_panel.update_live_frame(fr, kin_res)
        self.lbl_frame_info.setText(f'{idx + 1} / {len(self.frames)}')

    def _on_seam_selected(self, seam_id: str, auto_focus: bool = False) -> None:
        if self.current_plan is None:
            return
        self.scene_view.highlight_seam(seam_id)
        self.left_panel.select_seam_by_id(seam_id)
        aud = next((a for a in self.current_plan.reachability_audit if a.seam_id == seam_id), None)
        if aud is not None:
            self.right_panel.show_seam_diagnostic(aud)
        if auto_focus:
            st_xy = None
            if aud and aud.assigned_station_ids:
                st = next((s for s in self.current_plan.weld_stations if s.station_id == aud.assigned_station_ids[0]), None)
                if st is not None:
                    st_xy = (float(st.dog_pose_map_xyyaw[0]), float(st.dog_pose_map_xyyaw[1]))
            self.scene_view.focus_seam(seam_id, station_xy=st_xy)

    def _on_seam_picked_3d(self, seam_id: str) -> None:
        self._on_seam_selected(seam_id, auto_focus=False)

    def _on_seam_selected_from_list(self, seam_id: str) -> None:
        self._on_seam_selected(seam_id, auto_focus=self.left_panel.chk_auto_focus_3d.isChecked())

    def _on_focus_seam_requested(self, seam_id: str) -> None:
        self._on_seam_selected(seam_id, auto_focus=True)

    def _on_station_selected(self, station_id: str) -> None:
        if not self.frames:
            return
        for i, fr in enumerate(self.frames):
            if fr.station_id == station_id and fr.phase in (
                'CAPTURE_MOVE', 'CAPTURE_SHOT', 'WELD_APPROACH', 'WELD_EXEC',
                'READY_APPROACH', 'FINE_SCAN', 'STATION_READY',
            ):
                self._pause()
                self.slider.setValue(i)
                return

    # --------------------------------------------------------------------------
    # 焊缝工艺顺序调整与参数异步重算
    # --------------------------------------------------------------------------

    def _on_apply_seam_order(self, req: SeamOrderUpdateRequest) -> None:
        if self.api is None or self.current_plan is None:
            return
        try:
            self.pb_job.setFormat('正在应用焊缝工艺顺序...')
            res = self.api.update_seam_order(self.current_plan.metadata.plan_id, req)
            if res['mode'] == 'instant_reorder':
                new_plan = MissionPlan.model_validate(res['plan'])
                old_id = self.current_plan.metadata.plan_id
                self.load_mission_plan(new_plan)
                self.pb_job.setValue(100)
                self.pb_job.setFormat('焊缝顺序已秒级更新')
                try:
                    cmp = self.api.compare_plans(old_id, new_plan.metadata.plan_id)
                    self.right_panel.show_comparison(cmp)
                except Exception:
                    pass
            else:
                self._start_job_polling(res['job']['job_id'])
        except Exception as exc:
            QMessageBox.warning(self, '更新焊缝顺序失败', str(exc))

    def _on_replan_submitted(self, req: ReplanRequest) -> None:
        if self.api is None:
            QMessageBox.warning(self, '未连接后端', '请先连接远程服务器或启用一键本地直连。')
            return
        # 自动携带用户当前在左侧编排好的焊缝工艺顺序
        if self.left_panel.edited_seam_order:
            req.seam_order = list(self.left_panel.edited_seam_order)
            req.enforce_strict_seam_order = self.left_panel.chk_strict_order.isChecked()
        try:
            job = self.api.submit_replan(req)
            self._start_job_polling(job['job_id'])
        except Exception as exc:
            QMessageBox.warning(self, '提交重算失败', str(exc))

    def _start_job_polling(self, job_id: str) -> None:
        if self.poll_worker is not None and self.poll_worker.isRunning():
            self.poll_worker.request_stop()
            self.poll_worker.wait(1000)
        self.pb_job.setValue(2)
        self.pb_job.setFormat('后端重算中...')
        self.poll_worker = JobPollWorker(self.api, job_id, self)
        self.poll_worker.progress_changed.connect(self._on_job_progress)
        self.poll_worker.job_succeeded.connect(self._on_job_succeeded)
        self.poll_worker.job_failed.connect(self._on_job_failed)
        self.poll_worker.start()

    def _on_job_progress(self, status: Dict[str, Any]) -> None:
        pct = int(round(float(status.get('progress_pct', 0.0))))
        self.pb_job.setValue(pct)
        self.pb_job.setFormat(f"{pct}% {status.get('stage', '')}")

    def _on_job_succeeded(self, status: Dict[str, Any]) -> None:
        pid = status.get('plan_id')
        base_pid = status.get('base_plan_id') or self.baseline_plan_id
        self.pb_job.setValue(100)
        self.pb_job.setFormat('重算完成 ✓')
        if pid and self.api:
            new_plan = self.api.get_plan(pid)
            self.load_mission_plan(new_plan)
            if base_pid and base_pid != pid:
                try:
                    cmp = self.api.compare_plans(base_pid, pid)
                    self.right_panel.show_comparison(cmp)
                except Exception:
                    pass

    def _on_job_failed(self, err: str) -> None:
        self.pb_job.setFormat('重算失败')
        QMessageBox.critical(self, '后端规划失败', err)

    # --------------------------------------------------------------------------
    # 播放控制与导出
    # --------------------------------------------------------------------------

    def _toggle_play(self) -> None:
        if self.is_playing:
            self._pause()
        else:
            self._play()

    def _play(self) -> None:
        if not self.frames:
            return
        self.is_playing = True
        self.btn_play.setText('⏸ 暂停')
        interval = max(12, int(round(40.0 / max(0.25, self.speed_mult))))
        self.play_timer.setInterval(interval)
        self.play_timer.start()

    def _pause(self) -> None:
        self.is_playing = False
        self.btn_play.setText('▶ 播放')
        self.play_timer.stop()

    def _reset_playback(self) -> None:
        self._pause()
        if self.frames:
            self.slider.setValue(0)

    def _on_speed_changed(self) -> None:
        self.speed_mult = float(self.cb_speed.currentData() or 1.0)
        if self.is_playing:
            self.play_timer.setInterval(max(12, int(round(40.0 / max(0.25, self.speed_mult)))))

    def _on_slider_moved(self, val: int) -> None:
        self._render_frame(val)

    def _on_tick(self) -> None:
        if not self.frames:
            return
        nxt = (self.cur_frame_idx + 1) % len(self.frames)
        self.slider.blockSignals(True)
        self.slider.setValue(nxt)
        self.slider.blockSignals(False)
        self._render_frame(nxt)

    def _export_json(self) -> None:
        if not self.api or not self.current_plan:
            return
        pid = self.current_plan.metadata.plan_id
        path, _ = QFileDialog.getSaveFileName(self, '导出三阶段精简任务包 JSON', f'mission_handoff_zu7_{pid}.json', 'JSON (*.json)')
        if not path:
            return
        try:
            data = self.api.export_json_bytes(pid)
            with open(path, 'wb') as f:
                f.write(data)
            QMessageBox.information(self, '导出成功', f'已保存三阶段精简带注释团队交付任务包：\n{path}')
        except Exception as exc:
            QMessageBox.warning(self, '导出失败', str(exc))

    def _export_html(self) -> None:
        if not self.api or not self.current_plan:
            return
        pid = self.current_plan.metadata.plan_id
        path, _ = QFileDialog.getSaveFileName(self, '导出甲方评审 HTML 报告', f'mission_report_zu7_{pid}.html', 'HTML (*.html)')
        if not path:
            return
        try:
            data = self.api.export_html_bytes(pid)
            with open(path, 'wb') as f:
                f.write(data)
            QMessageBox.information(self, '导出成功', f'已保存单文件离线 HTML 报告：\n{path}')
        except Exception as exc:
            QMessageBox.warning(self, '导出失败', str(exc))

    def closeEvent(self, event) -> None:
        self._pause()
        if self.poll_worker is not None and self.poll_worker.isRunning():
            self.poll_worker.request_stop()
            self.poll_worker.wait(1000)
        self.scene_view.close_plotter()
        self.local_launcher.stop()
        super().closeEvent(event)
