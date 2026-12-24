"""
================================================================================
文件：client_qt/workspace_panel.py
用途：Qt 客户端「资产与场景输入管理」面板（支持所有硬件/工件/环境 CAD 的上传、
      替换、删除与 6-DoF 实时调位预览，彻底解耦真实私有资产与代码仓库）。
================================================================================
"""
from typing import Any, Dict, List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.nav2d import detect_scene_layout_warnings
from shared.config_models import (
    EnvironmentObstacleCreateBox,
    EnvironmentObstacleTransformUpdate,
    HardwareTransformUpdate,
    WorkpieceTransformUpdate,
)


def _make_spin(lo: float, hi: float, step: float, decimals: int = 3, suffix: str = '') -> QDoubleSpinBox:
    sp = QDoubleSpinBox()
    sp.setRange(lo, hi)
    sp.setSingleStep(step)
    sp.setDecimals(decimals)
    if suffix:
        sp.setSuffix(suffix)
    return sp


class WorkspaceAssetsPanel(QWidget):
    """硬件、工件与环境 CAD 上传替换及 6-DoF 实时调位面板。"""

    # 上传/替换/删除信号
    upload_cad_requested = Signal(str, str, str, str, float)  # category, file_path, item_id, label, unit_scale
    upload_seams_requested = Signal(str, str)                 # workpiece_id, file_path
    delete_workpiece_requested = Signal(str)
    add_env_box_requested = Signal(object)                    # EnvironmentObstacleCreateBox
    delete_env_requested = Signal(str)
    reset_workspace_requested = Signal()

    # 实时 3D 预览与布局碰撞预警信号（修改数值立即刷新 3D 矩阵并检测多工件/障碍碰撞）
    workpiece_preview_changed = Signal(str, list, list, float)                 # wid, xyz, rpy_deg, scale
    env_preview_changed = Signal(str, list, list, float, list, bool)           # oid, xyz, rpy_deg, scale, size_xyz, enabled
    layout_warnings_changed = Signal(list, list)                               # warnings_list, colliding_ids

    # 持久化提交到后端与快速重算信号
    workpiece_transform_commit = Signal(str, object)          # wid, WorkpieceTransformUpdate
    workpiece_order_commit = Signal(list)                     # List[str] 新多工件作业先后顺序
    env_transform_commit = Signal(str, object)                # oid, EnvironmentObstacleTransformUpdate
    hardware_transform_commit = Signal(object)                # HardwareTransformUpdate
    quick_replan_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._ws_state: Optional[Dict[str, Any]] = None
        self._wp_order: List[str] = []
        self._wp_by_id: Dict[str, Dict[str, Any]] = {}
        self._env_by_id: Dict[str, Dict[str, Any]] = {}
        self._last_warnings: List[Dict[str, Any]] = []
        self._dog_min_gap_m: float = 0.58
        self._loading = False

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setSpacing(8)

        # 顶部资产模式指示条与实时多工件/障碍碰撞警告条
        self.lbl_asset_mode = QLabel('资产状态：等待连接后端...')
        self.lbl_asset_mode.setWordWrap(True)
        self.lbl_asset_mode.setStyleSheet('padding:6px; border-radius:5px; background:#1e293b; color:#38bdf8; font-weight:600;')
        lay.addWidget(self.lbl_asset_mode)

        self.lbl_collision_warn = QLabel('')
        self.lbl_collision_warn.setWordWrap(True)
        self.lbl_collision_warn.setVisible(False)
        lay.addWidget(self.lbl_collision_warn)

        # ======================================================================
        # 1. 硬件 CAD 替换与安装外参微调
        # ======================================================================
        hw_box = QGroupBox('① 硬件 CAD 替换与安装外参（可替换机器狗/臂/焊枪/相机）')
        hw_l = QVBoxLayout(hw_box)
        row_hw_up = QHBoxLayout()
        self.cb_hw_slot = QComboBox()
        self.cb_hw_slot.addItem('机器狗机身 CAD (STL/OBJ)', 'hardware_dog')
        self.cb_hw_slot.addItem('机械臂模型 / URDF', 'hardware_arm')
        self.cb_hw_slot.addItem('焊枪 CAD (STL/OBJ)', 'hardware_torch')
        self.cb_hw_slot.addItem('精配准相机 CAD (STL/OBJ)', 'hardware_sensor')
        self.cb_cad_unit = QComboBox()
        self.cb_cad_unit.addItem('单位: 米 (×1.0)', 1.0)
        self.cb_cad_unit.addItem('单位: 毫米 (×0.001)', 0.001)
        row_hw_up.addWidget(self.cb_hw_slot, 2)
        row_hw_up.addWidget(self.cb_cad_unit, 1)
        hw_l.addLayout(row_hw_up)

        self.btn_upload_hw = QPushButton('上传 / 替换选中硬件 CAD')
        hw_l.addWidget(self.btn_upload_hw)

        hw_grid = QGridLayout()
        self.sp_arm_x = _make_spin(-0.5, 0.5, 0.01, 3, ' m')
        self.sp_arm_y = _make_spin(-0.5, 0.5, 0.01, 3, ' m')
        self.sp_arm_z = _make_spin(-0.2, 0.5, 0.01, 3, ' m')
        self.sp_arm_yaw = _make_spin(-180.0, 180.0, 5.0, 1, '°')
        self.sp_arm_mass = _make_spin(2.0, 80.0, 0.5, 1, ' kg')
        hw_grid.addWidget(QLabel('装臂 X:'), 0, 0)
        hw_grid.addWidget(self.sp_arm_x, 0, 1)
        hw_grid.addWidget(QLabel('装臂 Y:'), 0, 2)
        hw_grid.addWidget(self.sp_arm_y, 0, 3)
        hw_grid.addWidget(QLabel('装臂 Z:'), 1, 0)
        hw_grid.addWidget(self.sp_arm_z, 1, 1)
        hw_grid.addWidget(QLabel('装臂 Yaw:'), 1, 2)
        hw_grid.addWidget(self.sp_arm_yaw, 1, 3)
        hw_grid.addWidget(QLabel('臂自重:'), 2, 0)
        hw_grid.addWidget(self.sp_arm_mass, 2, 1)
        self.btn_apply_hw = QPushButton('应用硬件外参')
        hw_grid.addWidget(self.btn_apply_hw, 2, 2, 1, 2)
        hw_l.addLayout(hw_grid)
        lay.addWidget(hw_box)

        # ======================================================================
        # 2. 工件 CAD 上传、替换与 6-DoF 实时调位
        # ======================================================================
        wp_box = QGroupBox('② 工件 CAD 上传、替换与 6-DoF 实时调位')
        wp_l = QVBoxLayout(wp_box)

        self.tbl_wps = QTableWidget(0, 5)
        self.tbl_wps.setHorizontalHeaderLabels(['顺序', 'ID', '名称', '焊缝', '启用'])
        self.tbl_wps.setSelectionBehavior(QTableWidget.SelectRows)
        self.tbl_wps.setSelectionMode(QTableWidget.SingleSelection)
        self.tbl_wps.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tbl_wps.setAlternatingRowColors(True)
        self.tbl_wps.setMouseTracking(True)
        self.tbl_wps.viewport().setMouseTracking(True)
        self.tbl_wps.setCursor(Qt.PointingHandCursor)
        self.tbl_wps.verticalHeader().setVisible(False)
        self.tbl_wps.verticalHeader().setDefaultSectionSize(28)
        self.tbl_wps.setMaximumHeight(125)
        wh = self.tbl_wps.horizontalHeader()
        wh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        wh.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        wh.setSectionResizeMode(2, QHeaderView.Stretch)
        wh.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        wh.setSectionResizeMode(4, QHeaderView.ResizeToContents)
        wp_l.addWidget(self.tbl_wps)

        # 当前选中工件状态反馈条
        self.lbl_sel_wp_banner = QLabel('当前编辑工件：—')
        self.lbl_sel_wp_banner.setStyleSheet(
            'padding: 4px 8px; border-radius: 4px; background-color: #172554; '
            'border: 1px solid #38bdf8; color: #e0f2fe; font-weight: 700; font-size: 11px;'
        )
        wp_l.addWidget(self.lbl_sel_wp_banner)

        wp_ord_btns = QHBoxLayout()
        self.btn_wp_up = QPushButton('多工件顺序：上移 ↑')
        self.btn_wp_down = QPushButton('多工件顺序：下移 ↓')
        wp_ord_btns.addWidget(self.btn_wp_up)
        wp_ord_btns.addWidget(self.btn_wp_down)
        wp_l.addLayout(wp_ord_btns)

        wp_btns = QHBoxLayout()
        self.btn_add_wp = QPushButton('+ 上传新工件')
        self.btn_rep_wp = QPushButton('替换 CAD')
        self.btn_up_seams = QPushButton('上传焊缝 JSON')
        self.btn_del_wp = QPushButton('删除')
        for b in (self.btn_add_wp, self.btn_rep_wp, self.btn_up_seams, self.btn_del_wp):
            wp_btns.addWidget(b)
        wp_l.addLayout(wp_btns)

        wp_g = QGridLayout()
        self.sp_wp_x = _make_spin(-6.0, 10.0, 0.05, 3, ' m')
        self.sp_wp_y = _make_spin(-6.0, 6.0, 0.05, 3, ' m')
        self.sp_wp_z = _make_spin(0.05, 1.50, 0.05, 3, ' m')
        self.sp_wp_r = _make_spin(-180.0, 180.0, 5.0, 1, '°')
        self.sp_wp_p = _make_spin(-180.0, 180.0, 5.0, 1, '°')
        self.sp_wp_yaw = _make_spin(-180.0, 180.0, 5.0, 1, '°')
        self.sp_wp_scale = _make_spin(0.001, 10.0, 0.05, 3, '×')
        self.sp_wp_scale.setValue(1.0)
        self.chk_wp_en = QCheckBox('参与本次仿真')
        wp_g.addWidget(QLabel('X:'), 0, 0); wp_g.addWidget(self.sp_wp_x, 0, 1)
        wp_g.addWidget(QLabel('Y:'), 0, 2); wp_g.addWidget(self.sp_wp_y, 0, 3)
        wp_g.addWidget(QLabel('Z:'), 1, 0); wp_g.addWidget(self.sp_wp_z, 1, 1)
        wp_g.addWidget(QLabel('缩放:'), 1, 2); wp_g.addWidget(self.sp_wp_scale, 1, 3)
        wp_g.addWidget(QLabel('Roll:'), 2, 0); wp_g.addWidget(self.sp_wp_r, 2, 1)
        wp_g.addWidget(QLabel('Pitch:'), 2, 2); wp_g.addWidget(self.sp_wp_p, 2, 3)
        wp_g.addWidget(QLabel('Yaw:'), 3, 0); wp_g.addWidget(self.sp_wp_yaw, 3, 1)
        wp_g.addWidget(self.chk_wp_en, 3, 2, 1, 2)
        wp_l.addLayout(wp_g)

        self.btn_commit_wp = QPushButton('保存工件 6-DoF 位姿到服务端')
        wp_l.addWidget(self.btn_commit_wp)
        lay.addWidget(wp_box)

        # ======================================================================
        # 3. 环境 / 工装障碍 CAD 上传与 6-DoF 实时调位
        # ======================================================================
        env_box = QGroupBox('③ 环境 / 工装障碍 CAD 上传与 6-DoF 调位（接入 FCL & A* 避障）')
        env_l = QVBoxLayout(env_box)

        self.tbl_envs = QTableWidget(0, 4)
        self.tbl_envs.setHorizontalHeaderLabels(['ID', '名称', '类型', '避障'])
        self.tbl_envs.setSelectionBehavior(QTableWidget.SelectRows)
        self.tbl_envs.setSelectionMode(QTableWidget.SingleSelection)
        self.tbl_envs.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tbl_envs.setAlternatingRowColors(True)
        self.tbl_envs.setMouseTracking(True)
        self.tbl_envs.viewport().setMouseTracking(True)
        self.tbl_envs.setCursor(Qt.PointingHandCursor)
        self.tbl_envs.verticalHeader().setVisible(False)
        self.tbl_envs.verticalHeader().setDefaultSectionSize(28)
        self.tbl_envs.setMaximumHeight(115)
        eh = self.tbl_envs.horizontalHeader()
        eh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        eh.setSectionResizeMode(1, QHeaderView.Stretch)
        eh.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        eh.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        env_l.addWidget(self.tbl_envs)

        env_btns = QHBoxLayout()
        self.btn_add_env_cad = QPushButton('+ 上传环境 CAD')
        self.btn_add_env_box = QPushButton('+ 添加障碍盒')
        self.btn_del_env = QPushButton('删除障碍')
        for b in (self.btn_add_env_cad, self.btn_add_env_box, self.btn_del_env):
            env_btns.addWidget(b)
        env_l.addLayout(env_btns)

        env_g = QGridLayout()
        self.sp_env_x = _make_spin(-8.0, 12.0, 0.05, 3, ' m')
        self.sp_env_y = _make_spin(-8.0, 8.0, 0.05, 3, ' m')
        self.sp_env_z = _make_spin(-1.0, 3.0, 0.05, 3, ' m')
        self.sp_env_r = _make_spin(-180.0, 180.0, 5.0, 1, '°')
        self.sp_env_p = _make_spin(-180.0, 180.0, 5.0, 1, '°')
        self.sp_env_yaw = _make_spin(-180.0, 180.0, 5.0, 1, '°')
        self.sp_env_lx = _make_spin(0.02, 10.0, 0.05, 3, ' m')
        self.sp_env_ly = _make_spin(0.02, 10.0, 0.05, 3, ' m')
        self.sp_env_lz = _make_spin(0.02, 6.0, 0.05, 3, ' m')
        self.sp_env_lx.setValue(0.40)
        self.sp_env_ly.setValue(0.40)
        self.sp_env_lz.setValue(1.00)
        self.sp_env_scale = _make_spin(0.001, 10.0, 0.05, 3, '×')
        self.sp_env_scale.setValue(1.0)
        self.chk_env_en = QCheckBox('启用碰撞避障')
        env_g.addWidget(QLabel('X:'), 0, 0); env_g.addWidget(self.sp_env_x, 0, 1)
        env_g.addWidget(QLabel('Y:'), 0, 2); env_g.addWidget(self.sp_env_y, 0, 3)
        env_g.addWidget(QLabel('Z:'), 1, 0); env_g.addWidget(self.sp_env_z, 1, 1)
        env_g.addWidget(QLabel('网格缩放:'), 1, 2); env_g.addWidget(self.sp_env_scale, 1, 3)
        env_g.addWidget(QLabel('长 Lx:'), 2, 0); env_g.addWidget(self.sp_env_lx, 2, 1)
        env_g.addWidget(QLabel('宽 Ly:'), 2, 2); env_g.addWidget(self.sp_env_ly, 2, 3)
        env_g.addWidget(QLabel('高 Lz:'), 3, 0); env_g.addWidget(self.sp_env_lz, 3, 1)
        env_g.addWidget(self.chk_env_en, 3, 2, 1, 2)
        env_g.addWidget(QLabel('Roll:'), 4, 0); env_g.addWidget(self.sp_env_r, 4, 1)
        env_g.addWidget(QLabel('Pitch:'), 4, 2); env_g.addWidget(self.sp_env_p, 4, 3)
        env_g.addWidget(QLabel('Yaw:'), 5, 0); env_g.addWidget(self.sp_env_yaw, 5, 1)
        env_l.addLayout(env_g)

        self.btn_commit_env = QPushButton('保存障碍尺寸与 6-DoF 位姿到服务端')
        env_l.addWidget(self.btn_commit_env)
        lay.addWidget(env_box)

        # 底部一键按当前上传/调位结果重算 + 重置
        foot = QHBoxLayout()
        self.btn_quick_replan = QPushButton('按当前场景布局快速重算')
        self.btn_quick_replan.setObjectName('primaryBtn')
        self.btn_quick_replan.setMinimumHeight(34)
        self.btn_reset_ws = QPushButton('重置默认场景')
        foot.addWidget(self.btn_quick_replan, 2)
        foot.addWidget(self.btn_reset_ws, 1)
        lay.addLayout(foot)
        lay.addStretch(1)

        scroll.setWidget(inner)
        outer.addWidget(scroll)

        # 绑定事件
        self.btn_upload_hw.clicked.connect(self._on_upload_hw)
        self.btn_apply_hw.clicked.connect(self._on_apply_hw)
        self.tbl_wps.itemSelectionChanged.connect(self._on_wp_selected)
        self.btn_wp_up.clicked.connect(lambda: self._move_wp_order(-1))
        self.btn_wp_down.clicked.connect(lambda: self._move_wp_order(+1))
        self.btn_add_wp.clicked.connect(lambda: self._on_upload_wp(replace=False))
        self.btn_rep_wp.clicked.connect(lambda: self._on_upload_wp(replace=True))
        self.btn_up_seams.clicked.connect(self._on_upload_seams)
        self.btn_del_wp.clicked.connect(self._on_del_wp)
        self.btn_commit_wp.clicked.connect(self._on_commit_wp)
        for sp in (self.sp_wp_x, self.sp_wp_y, self.sp_wp_z, self.sp_wp_r, self.sp_wp_p, self.sp_wp_yaw, self.sp_wp_scale):
            sp.valueChanged.connect(self._emit_wp_preview)
        self.chk_wp_en.toggled.connect(self._emit_wp_preview)

        self.tbl_envs.itemSelectionChanged.connect(self._on_env_selected)
        self.btn_add_env_cad.clicked.connect(self._on_upload_env)
        self.btn_add_env_box.clicked.connect(self._on_add_env_box)
        self.btn_del_env.clicked.connect(self._on_del_env)
        self.btn_commit_env.clicked.connect(self._on_commit_env)
        for sp in (
            self.sp_env_x, self.sp_env_y, self.sp_env_z,
            self.sp_env_r, self.sp_env_p, self.sp_env_yaw,
            self.sp_env_lx, self.sp_env_ly, self.sp_env_lz, self.sp_env_scale,
        ):
            sp.valueChanged.connect(self._emit_env_preview)
        self.chk_env_en.toggled.connect(self._emit_env_preview)

        self.btn_quick_replan.clicked.connect(self.quick_replan_requested.emit)
        self.btn_reset_ws.clicked.connect(self.reset_workspace_requested.emit)

    def load_workspace_state(self, ws: Dict[str, Any]) -> None:
        """从服务端状态刷新硬件外参、工件清单与环境障碍清单。"""
        self._loading = True
        self._ws_state = ws
        mode = ws.get('asset_mode', 'local_real')
        mode_zh = {
            'local_real': '本地真实私有资产（未入库 Git）',
            'synthetic_demo': '脱敏占位演示模式（无真实资产，请点击下方上传真实 CAD 替换）',
            'custom_uploaded': '已加载自定义上传 CAD 资产（可实时调位并重算）',
        }.get(mode, mode)
        self.lbl_asset_mode.setText(f'资产模式：{mode_zh}')

        # 刷新硬件安装外参
        hm = ws.get('hardware_mounts', {})
        ax, ay, az = hm.get('dog_to_arm_xyz_m', [0.0, 0.0, 0.0814])
        _, _, ayaw = hm.get('dog_to_arm_rpy_deg', [0.0, 0.0, 0.0])
        self.sp_arm_x.setValue(float(ax))
        self.sp_arm_y.setValue(float(ay))
        self.sp_arm_z.setValue(float(az))
        self.sp_arm_yaw.setValue(float(ayaw))
        self.sp_arm_mass.setValue(float(hm.get('arm_real_total_mass_kg', 22.0)))

        # 刷新工件表（显示多工件执行顺序 #1, #2, ...）
        prev_wid = self._selected_wp_id()
        wps = ws.get('workpieces', [])
        self._wp_order = [w['workpiece_id'] for w in wps]
        self._wp_by_id = {w['workpiece_id']: w for w in wps}
        self.tbl_wps.blockSignals(True)
        self.tbl_wps.setRowCount(len(wps))
        sel_r = 0
        for r, w in enumerate(wps):
            wid = w['workpiece_id']
            if wid == prev_wid:
                sel_r = r
            ord_idx = int(w.get('order_index', r + 1))
            it_ord = QTableWidgetItem(f'#{ord_idx}')
            it_ord.setData(Qt.UserRole, wid)
            it_ord.setTextAlignment(Qt.AlignCenter)
            it0 = QTableWidgetItem(wid)
            it1 = QTableWidgetItem(str(w.get('label', wid)))
            it2 = QTableWidgetItem(str(w.get('seam_count', 0)))
            it2.setTextAlignment(Qt.AlignCenter)
            it3 = QTableWidgetItem('✓' if w.get('enabled', True) else '—')
            it3.setTextAlignment(Qt.AlignCenter)
            for c, it in enumerate((it_ord, it0, it1, it2, it3)):
                self.tbl_wps.setItem(r, c, it)
        self.tbl_wps.blockSignals(False)
        if wps:
            self.tbl_wps.selectRow(sel_r)
            self._populate_wp_spins(wps[sel_r]['workpiece_id'])

        # 刷新环境障碍表（新增障碍时优先选中最新项以便立刻调整长宽高与位置）
        prev_oid = self._selected_env_id()
        prev_cnt = len(self._env_by_id)
        envs = ws.get('environment_obstacles', [])
        self._env_by_id = {e['obstacle_id']: e for e in envs}
        self.tbl_envs.blockSignals(True)
        self.tbl_envs.setRowCount(len(envs))
        sel_e = len(envs) - 1 if (len(envs) > prev_cnt and envs) else 0
        for r, e in enumerate(envs):
            oid = e['obstacle_id']
            if oid == prev_oid and len(envs) <= prev_cnt:
                sel_e = r
            it0 = QTableWidgetItem(oid)
            it0.setData(Qt.UserRole, oid)
            it1 = QTableWidgetItem(str(e.get('name', oid)))
            it2 = QTableWidgetItem('CAD网格' if e.get('kind') == 'mesh' else '障碍盒')
            it2.setTextAlignment(Qt.AlignCenter)
            it3 = QTableWidgetItem('✓' if e.get('enabled', True) else '关')
            it3.setTextAlignment(Qt.AlignCenter)
            for c, it in enumerate((it0, it1, it2, it3)):
                self.tbl_envs.setItem(r, c, it)
        self.tbl_envs.blockSignals(False)
        if envs:
            self.tbl_envs.selectRow(sel_e)
            self._populate_env_spins(envs[sel_e]['obstacle_id'])

        self._loading = False
        self._apply_warnings_ui(ws.get('layout_warnings', []) or [])

    def set_dog_min_gap_m(self, gap_m: float) -> None:
        """同步机器狗避障安全半径（用于实时通道过窄检测阈值）。"""
        self._dog_min_gap_m = max(0.30, float(gap_m))
        if self._wp_by_id:
            self._evaluate_live_layout_warnings()

    def has_blocking_collision(self) -> bool:
        """当前布局是否存在 3D 重叠碰撞（severity=='error'）。"""
        return any(w.get('severity') == 'error' for w in self._last_warnings)

    def current_collision_messages(self) -> List[str]:
        return [str(w.get('message', '')) for w in self._last_warnings if w.get('severity') == 'error']

    def _apply_warnings_ui(self, warnings: List[Dict[str, Any]]) -> None:
        self._last_warnings = list(warnings or [])
        colliding_ids: List[str] = []
        for w in self._last_warnings:
            if w.get('severity') == 'error':
                for item_id in w.get('ids', []):
                    if item_id not in colliding_ids:
                        colliding_ids.append(item_id)

        if not self._last_warnings:
            self.lbl_collision_warn.setVisible(False)
            self.lbl_collision_warn.setText('')
        else:
            has_err = any(w.get('severity') == 'error' for w in self._last_warnings)
            lines = [('✖ ' if w.get('severity') == 'error' else '▲ ') + str(w.get('message', '')) for w in self._last_warnings[:4]]
            if len(self._last_warnings) > 4:
                lines.append(f'… 另有 {len(self._last_warnings) - 4} 条布局提醒')
            self.lbl_collision_warn.setText('\n'.join(lines))
            if has_err:
                self.lbl_collision_warn.setStyleSheet(
                    'padding:7px; border-radius:5px; background:#7f1d1d; border:1px solid #ef4444; color:#fecaca; font-weight:700;'
                )
            else:
                self.lbl_collision_warn.setStyleSheet(
                    'padding:7px; border-radius:5px; background:#78350f; border:1px solid #f59e0b; color:#fde68a; font-weight:600;'
                )
            self.lbl_collision_warn.setVisible(True)
        self.layout_warnings_changed.emit(self._last_warnings, colliding_ids)

    def _evaluate_live_layout_warnings(self) -> None:
        """按界面当前微调框瞬时位姿实时检测多工件与环境障碍 3D 碰撞及通道过窄。"""
        if not self._wp_by_id:
            return
        sel_wid = self._selected_wp_id()
        sel_oid = self._selected_env_id()
        live_wps = []
        for wid in self._wp_order:
            w = self._wp_by_id.get(wid)
            if not w:
                continue
            item = {
                'workpiece_id': wid,
                'label': w.get('label', wid),
                'enabled': w.get('enabled', True),
                'xyz_m': list(w.get('xyz_m', [0.0, 0.0, 0.45])),
                'rpy_deg': list(w.get('rpy_deg', [0.0, 0.0, 0.0])),
                'bbox_min_wp_m': list(w.get('bbox_min_wp_m', [-0.5, -0.5, 0.0])),
                'bbox_max_wp_m': list(w.get('bbox_max_wp_m', [0.5, 0.5, 0.2])),
                '_preview_scale_ratio': 1.0,
            }
            if wid == sel_wid:
                orig_s = max(1e-6, float(w.get('scale', 1.0)))
                item['xyz_m'] = [float(self.sp_wp_x.value()), float(self.sp_wp_y.value()), float(self.sp_wp_z.value())]
                item['rpy_deg'] = [float(self.sp_wp_r.value()), float(self.sp_wp_p.value()), float(self.sp_wp_yaw.value())]
                item['enabled'] = self.chk_wp_en.isChecked()
                item['_preview_scale_ratio'] = float(self.sp_wp_scale.value()) / orig_s
            live_wps.append(item)

        live_envs = []
        for oid, e in self._env_by_id.items():
            item = {
                'obstacle_id': oid,
                'name': e.get('name', oid),
                'kind': e.get('kind', 'box'),
                'enabled': e.get('enabled', True),
                'xyz_m': list(e.get('xyz_m', [0.0, 0.0, 0.5])),
                'center_xyz_m': list(e.get('center_xyz_m', e.get('xyz_m', [0.0, 0.0, 0.5]))),
                'rpy_deg': list(e.get('rpy_deg', [0.0, 0.0, 0.0])),
                'size_xyz_m': list(e.get('size_xyz_m', [0.4, 0.4, 1.0])),
                'scale': float(e.get('scale', 1.0)),
            }
            if oid == sel_oid:
                xyz_e = [float(self.sp_env_x.value()), float(self.sp_env_y.value()), float(self.sp_env_z.value())]
                item['xyz_m'] = xyz_e
                item['center_xyz_m'] = xyz_e
                item['rpy_deg'] = [float(self.sp_env_r.value()), float(self.sp_env_p.value()), float(self.sp_env_yaw.value())]
                item['size_xyz_m'] = [float(self.sp_env_lx.value()), float(self.sp_env_ly.value()), float(self.sp_env_lz.value())]
                item['scale'] = float(self.sp_env_scale.value())
                item['enabled'] = self.chk_env_en.isChecked()
            live_envs.append(item)

        warns = detect_scene_layout_warnings(live_wps, live_envs, dog_min_gap_m=self._dog_min_gap_m)
        self._apply_warnings_ui(warns)

    def _move_wp_order(self, delta: int) -> None:
        """调整选中工件在多工件作业序列中的先后顺序（上移/下移）并同步到服务端。"""
        wid = self._selected_wp_id()
        if not wid or wid not in self._wp_order:
            return
        idx = self._wp_order.index(wid)
        dst = idx + int(delta)
        if dst < 0 or dst >= len(self._wp_order):
            return
        new_order = list(self._wp_order)
        new_order[idx], new_order[dst] = new_order[dst], new_order[idx]
        self._wp_order = new_order
        self.workpiece_order_commit.emit(new_order)

    def _selected_wp_id(self) -> Optional[str]:
        r = self.tbl_wps.currentRow()
        if r < 0:
            return None
        it = self.tbl_wps.item(r, 0)
        return it.data(Qt.UserRole) if it else None

    def _selected_env_id(self) -> Optional[str]:
        r = self.tbl_envs.currentRow()
        if r < 0:
            return None
        it = self.tbl_envs.item(r, 0)
        return it.data(Qt.UserRole) if it else None

    def _populate_wp_spins(self, wid: str) -> None:
        w = self._wp_by_id.get(wid)
        if not w:
            return
        self._loading = True
        ord_idx = (self._wp_order.index(wid) + 1) if wid in self._wp_order else 1
        self.lbl_sel_wp_banner.setText(
            f"✓ 当前编辑工件：#{ord_idx} {wid} — {w.get('label', wid)}（{'已启用' if w.get('enabled', True) else '已禁用'}）"
        )
        xyz = w.get('xyz_m', [0.0, 0.0, 0.45])
        rpy = w.get('rpy_deg', [0.0, 0.0, 0.0])
        self.sp_wp_x.setValue(float(xyz[0]))
        self.sp_wp_y.setValue(float(xyz[1]))
        self.sp_wp_z.setValue(float(xyz[2]))
        self.sp_wp_r.setValue(float(rpy[0]))
        self.sp_wp_p.setValue(float(rpy[1]))
        self.sp_wp_yaw.setValue(float(rpy[2]))
        self.sp_wp_scale.setValue(float(w.get('scale', 1.0)))
        self.chk_wp_en.setChecked(bool(w.get('enabled', True)))
        self._loading = False

    def _populate_env_spins(self, oid: str) -> None:
        e = self._env_by_id.get(oid)
        if not e:
            return
        self._loading = True
        xyz = e.get('xyz_m', [0.0, 0.0, 0.0])
        rpy = e.get('rpy_deg', [0.0, 0.0, 0.0])
        sz = e.get('size_xyz_m', [0.4, 0.4, 1.0])
        is_mesh = (e.get('kind') == 'mesh')
        self.sp_env_x.setValue(float(xyz[0]))
        self.sp_env_y.setValue(float(xyz[1]))
        self.sp_env_z.setValue(float(xyz[2]))
        self.sp_env_r.setValue(float(rpy[0]))
        self.sp_env_p.setValue(float(rpy[1]))
        self.sp_env_yaw.setValue(float(rpy[2]))
        self.sp_env_lx.setValue(float(sz[0]))
        self.sp_env_ly.setValue(float(sz[1]))
        self.sp_env_lz.setValue(float(sz[2]))
        self.sp_env_lx.setEnabled(not is_mesh)
        self.sp_env_ly.setEnabled(not is_mesh)
        self.sp_env_lz.setEnabled(not is_mesh)
        self.sp_env_scale.setValue(float(e.get('scale', 1.0)))
        self.sp_env_scale.setEnabled(is_mesh)
        self.chk_env_en.setChecked(bool(e.get('enabled', True)))
        self._loading = False

    def _on_wp_selected(self) -> None:
        wid = self._selected_wp_id()
        if wid:
            self._populate_wp_spins(wid)

    def _on_env_selected(self) -> None:
        oid = self._selected_env_id()
        if oid:
            self._populate_env_spins(oid)

    def _on_upload_hw(self) -> None:
        cat = str(self.cb_hw_slot.currentData())
        flt = 'CAD / URDF (*.stl *.STL *.obj *.ply *.step *.stp *.urdf)' if cat == 'hardware_arm' else '3D CAD (*.stl *.STL *.obj *.ply *.step *.stp)'
        path, _ = QFileDialog.getOpenFileName(self, '选择硬件 CAD 文件', '', flt)
        if not path:
            return
        scale = float(self.cb_cad_unit.currentData() or 1.0)
        self.upload_cad_requested.emit(cat, path, cat, '', scale)

    def _on_apply_hw(self) -> None:
        upd = HardwareTransformUpdate(
            dog_to_arm_xyz_m=[float(self.sp_arm_x.value()), float(self.sp_arm_y.value()), float(self.sp_arm_z.value())],
            dog_to_arm_rpy_deg=[0.0, 0.0, float(self.sp_arm_yaw.value())],
            arm_real_total_mass_kg=float(self.sp_arm_mass.value()),
        )
        self.hardware_transform_commit.emit(upd)

    def _on_upload_wp(self, replace: bool) -> None:
        path, _ = QFileDialog.getOpenFileName(self, '选择工件 CAD 文件', '', '3D CAD (*.stl *.STL *.obj *.ply *.step *.stp)')
        if not path:
            return
        item_id = ''
        if replace:
            item_id = self._selected_wp_id() or ''
        scale = float(self.cb_cad_unit.currentData() or 1.0)
        self.upload_cad_requested.emit('workpiece', path, item_id, '', scale)

    def _on_upload_seams(self) -> None:
        wid = self._selected_wp_id()
        if not wid:
            return
        path, _ = QFileDialog.getOpenFileName(self, f'为工件 {wid} 上传焊缝标注 JSON', '', 'JSON (*.json)')
        if path:
            self.upload_seams_requested.emit(wid, path)

    def _on_del_wp(self) -> None:
        wid = self._selected_wp_id()
        if wid:
            self.delete_workpiece_requested.emit(wid)

    def _emit_wp_preview(self) -> None:
        if self._loading:
            return
        wid = self._selected_wp_id()
        if not wid:
            return
        xyz = [float(self.sp_wp_x.value()), float(self.sp_wp_y.value()), float(self.sp_wp_z.value())]
        rpy = [float(self.sp_wp_r.value()), float(self.sp_wp_p.value()), float(self.sp_wp_yaw.value())]
        self.workpiece_preview_changed.emit(wid, xyz, rpy, float(self.sp_wp_scale.value()))
        self._evaluate_live_layout_warnings()

    def _on_commit_wp(self) -> None:
        wid = self._selected_wp_id()
        if not wid:
            return
        upd = WorkpieceTransformUpdate(
            xyz_m=[float(self.sp_wp_x.value()), float(self.sp_wp_y.value()), float(self.sp_wp_z.value())],
            rpy_deg=[float(self.sp_wp_r.value()), float(self.sp_wp_p.value()), float(self.sp_wp_yaw.value())],
            scale=float(self.sp_wp_scale.value()),
            enabled=self.chk_wp_en.isChecked(),
        )
        self.workpiece_transform_commit.emit(wid, upd)

    def _on_upload_env(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, '选择环境/工装障碍 CAD 文件', '', '3D CAD (*.stl *.STL *.obj *.ply *.step *.stp)')
        if not path:
            return
        scale = float(self.cb_cad_unit.currentData() or 1.0)
        self.upload_cad_requested.emit('environment', path, '', '', scale)

    def _on_add_env_box(self) -> None:
        name, ok = QInputDialog.getText(self, '添加参数化环境障碍盒', '障碍名称（如：立柱 / 围栏 / 物料架）:', text='车间立柱障碍')
        if not ok:
            return
        req = EnvironmentObstacleCreateBox(
            name=name.strip() or '车间障碍盒',
            center_xyz_m=[2.0, -1.4, 0.5],
            size_xyz_m=[0.35, 0.35, 1.0],
            rpy_deg=[0.0, 0.0, 0.0],
        )
        self.add_env_box_requested.emit(req)

    def _on_del_env(self) -> None:
        oid = self._selected_env_id()
        if oid:
            self.delete_env_requested.emit(oid)

    def _emit_env_preview(self) -> None:
        if self._loading:
            return
        oid = self._selected_env_id()
        if not oid:
            return
        xyz = [float(self.sp_env_x.value()), float(self.sp_env_y.value()), float(self.sp_env_z.value())]
        rpy = [float(self.sp_env_r.value()), float(self.sp_env_p.value()), float(self.sp_env_yaw.value())]
        sz = [float(self.sp_env_lx.value()), float(self.sp_env_ly.value()), float(self.sp_env_lz.value())]
        self.env_preview_changed.emit(oid, xyz, rpy, float(self.sp_env_scale.value()), sz, self.chk_env_en.isChecked())
        self._evaluate_live_layout_warnings()

    def _on_commit_env(self) -> None:
        oid = self._selected_env_id()
        if not oid:
            return
        e = self._env_by_id.get(oid, {})
        is_mesh = (e.get('kind') == 'mesh')
        upd = EnvironmentObstacleTransformUpdate(
            xyz_m=[float(self.sp_env_x.value()), float(self.sp_env_y.value()), float(self.sp_env_z.value())],
            rpy_deg=[float(self.sp_env_r.value()), float(self.sp_env_p.value()), float(self.sp_env_yaw.value())],
            scale=float(self.sp_env_scale.value()) if is_mesh else None,
            size_xyz_m=[float(self.sp_env_lx.value()), float(self.sp_env_ly.value()), float(self.sp_env_lz.value())] if (not is_mesh) else None,
            enabled=self.chk_env_en.isChecked(),
        )
        self.env_transform_commit.emit(oid, upd)
