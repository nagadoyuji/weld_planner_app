"""
================================================================================
文件：client_qt/widgets_panels.py
用途：Qt 客户端左右侧功能面板：
  1. LeftNavigatorPanel（左侧停靠区）：
     - Tab 1「焊缝列表与工艺顺序」：支持工件/状态/关键字筛选、选中焊缝预览扫描、
       以及给焊缝添加/调整焊接先后顺序（置顶 / 上移 / 下移 / 置底 / 重置 / 严格保序 /
       应用秒级重排 / 按新顺序重算站位）；
     - Tab 2「焊接站位与扫描任务树」：展示每站站姿、稳定角、FCL 间隙与按工艺序排列的
       扫描任务，双击任意任务即触发单缝扫描预览。
  2. RightInspectorPanel（右侧停靠区）：
     - Tab 1「重心稳定与诊断」：三色整机重心仪表、当前精配准扫描实时位姿/Zu7 关节角/
       FCL 间隙/焊接可达性结论、以及选中不可达焊缝的 7 类归因诊断卡；
     - Tab 2「双口径覆盖与对比」：2×2 双口径覆盖率卡片、7 类不可达分布、前后调参对比表；
     - Tab 3「单/多工件与参数重算」：自由勾选单工件或多工件、微调工件 Z/XY 摆放、
       开关激光 FOV 硬约束、切换五档多站姿 vs 固定站立、调整扫描步距与工作距并提交重算。
================================================================================
"""
from typing import Any, Dict, List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from shared.config_models import (
    PlanComparisonResponse,
    ReplanRequest,
    SeamOrderUpdateRequest,
    WorkpiecePlacementOverride,
)
from shared.enums import PlannerQuality, UNREACHABLE_REASON_ORDER
from shared.mission_models import MissionPlan, SeamReachabilityAudit
from .animation_engine import FrameState
from .workspace_panel import WorkspaceAssetsPanel


class LeftNavigatorPanel(QWidget):
    """左侧焊缝顺序编排列表 + 焊接站位与任务树面板。"""

    seam_selected = Signal(str)
    focus_seam_requested = Signal(str)
    preview_seam_requested = Signal(str)
    full_mission_requested = Signal()
    station_selected = Signal(str)
    apply_seam_order_requested = Signal(object)  # SeamOrderUpdateRequest

    def __init__(self, parent=None):
        super().__init__(parent)
        self.plan: Optional[MissionPlan] = None
        # 维护用户正在编辑的完整有序 seam_id 列表（独立于筛选视图）
        self.edited_seam_order: List[str] = []
        self._audit_by_id: Dict[str, SeamReachabilityAudit] = {}

        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        self.tabs = QTabWidget()
        lay.addWidget(self.tabs)

        # ---- Tab 1: 焊缝列表与工艺顺序 ----
        t_seam = QWidget()
        sl = QVBoxLayout(t_seam)
        sl.setContentsMargins(4, 6, 4, 4)
        sl.setSpacing(6)

        # 筛选栏
        frow = QHBoxLayout()
        self.cb_wp_filter = QComboBox()
        self.cb_wp_filter.addItem('全部工件', 'all')
        self.cb_st_filter = QComboBox()
        self.cb_st_filter.addItem('全部状态', 'all')
        self.cb_st_filter.addItem('可达/部分覆盖', 'reachable')
        self.cb_st_filter.addItem('不可达', 'unreachable')
        self.ed_search = QLineEdit()
        self.ed_search.setPlaceholderText('搜索焊缝 ID / 原因...')
        frow.addWidget(self.cb_wp_filter, 1)
        frow.addWidget(self.cb_st_filter, 1)
        sl.addLayout(frow)
        sl.addWidget(self.ed_search)

        # 焊缝表格（显示工艺顺序号、ID、状态、站位、主因，启用完整鼠标悬停高亮与手型指针反馈）
        self.tbl_seams = QTableWidget(0, 5)
        self.tbl_seams.setHorizontalHeaderLabels(['工艺序', '焊缝 ID', '状态', '站位', '主因'])
        self.tbl_seams.setSelectionBehavior(QTableWidget.SelectRows)
        self.tbl_seams.setSelectionMode(QTableWidget.SingleSelection)
        self.tbl_seams.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tbl_seams.setAlternatingRowColors(True)
        self.tbl_seams.setMouseTracking(True)
        self.tbl_seams.viewport().setMouseTracking(True)
        self.tbl_seams.setCursor(Qt.PointingHandCursor)
        self.tbl_seams.verticalHeader().setVisible(False)
        self.tbl_seams.verticalHeader().setDefaultSectionSize(28)
        hdr = self.tbl_seams.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.Stretch)
        sl.addWidget(self.tbl_seams, 1)

        # 实时选中焊缝状态提示条（点击焊缝立即给出明确反馈）
        self.lbl_sel_seam_banner = QLabel('当前未选中焊缝（单击选中并在 3D 高亮，双击预览该缝）')
        self.lbl_sel_seam_banner.setStyleSheet(
            'padding: 5px 8px; border-radius: 4px; background-color: #162238; '
            'border: 1px solid #334155; color: #94a3b8; font-size: 11px;'
        )
        sl.addWidget(self.lbl_sel_seam_banner)

        # 焊缝工艺顺序调整工具组（用户新增核心需求）
        ord_box = QGroupBox('焊缝焊接顺序编排（工艺优先级）')
        ol = QVBoxLayout(ord_box)
        ol.setSpacing(5)
        btn_row = QHBoxLayout()
        self.btn_top = QPushButton('置顶')
        self.btn_up = QPushButton('上移 ↑')
        self.btn_down = QPushButton('下移 ↓')
        self.btn_bottom = QPushButton('置底')
        self.btn_reset_ord = QPushButton('重置')
        for b in (self.btn_top, self.btn_up, self.btn_down, self.btn_bottom, self.btn_reset_ord):
            btn_row.addWidget(b)
        ol.addLayout(btn_row)

        self.chk_strict_order = QCheckBox('严格跨站保序（必要时拆站回访，严禁逆序施焊）')
        ol.addWidget(self.chk_strict_order)

        apply_row = QHBoxLayout()
        self.btn_apply_fast = QPushButton('应用顺序（秒级重排）')
        self.btn_apply_fast.setObjectName('primaryBtn')
        self.btn_apply_replan = QPushButton('按新顺序重算站位')
        apply_row.addWidget(self.btn_apply_fast)
        apply_row.addWidget(self.btn_apply_replan)
        ol.addLayout(apply_row)
        sl.addWidget(ord_box)

        # 左表 ↔ 3D 视窗快速联动工具栏 + 单缝三阶段独立预览
        focus_row = QHBoxLayout()
        self.chk_auto_focus_3d = QCheckBox('选中自动聚焦 3D 视角')
        self.chk_auto_focus_3d.setChecked(True)
        self.btn_focus_seam = QPushButton('📍 定位该缝')
        focus_row.addWidget(self.chk_auto_focus_3d, 2)
        focus_row.addWidget(self.btn_focus_seam, 1)
        sl.addLayout(focus_row)

        act_row = QHBoxLayout()
        self.btn_preview_scan = QPushButton('▶ 预览该缝（采集→焊接）')
        self.btn_preview_scan.setObjectName('accentBtn')
        self.btn_back_full = QPushButton('↺ 全流程回放')
        act_row.addWidget(self.btn_preview_scan, 2)
        act_row.addWidget(self.btn_back_full, 1)
        sl.addLayout(act_row)

        self.tabs.addTab(t_seam, '焊缝与工艺顺序')

        # ---- Tab 2: 焊接站位与任务树 ----
        t_st = QWidget()
        stl = QVBoxLayout(t_st)
        stl.setContentsMargins(4, 6, 4, 4)
        self.tree_stations = QTreeWidget()
        self.tree_stations.setHeaderLabels(['站位 / 采集与焊接任务', '站姿 / 工艺序', '指标'])
        self.tree_stations.setAlternatingRowColors(True)
        self.tree_stations.setMouseTracking(True)
        self.tree_stations.viewport().setMouseTracking(True)
        self.tree_stations.setCursor(Qt.PointingHandCursor)
        self.tree_stations.setColumnWidth(0, 165)
        self.tree_stations.setColumnWidth(1, 90)
        stl.addWidget(self.tree_stations)
        hint = QLabel('提示：单击站位定位视角，双击焊接任务直接预览该缝「采集→焊接」全过程。')
        hint.setWordWrap(True)
        hint.setStyleSheet('color:#94a3b8; font-size:11px;')
        stl.addWidget(hint)
        self.tabs.addTab(t_st, '站位与任务树')

        # 绑定交互信号
        self.cb_wp_filter.currentIndexChanged.connect(self._refresh_seam_table)
        self.cb_st_filter.currentIndexChanged.connect(self._refresh_seam_table)
        self.ed_search.textChanged.connect(self._refresh_seam_table)
        self.tbl_seams.itemSelectionChanged.connect(self._on_table_selection)
        self.tbl_seams.cellDoubleClicked.connect(self._on_table_double_click)

        self.btn_top.clicked.connect(lambda: self._move_selected('top'))
        self.btn_up.clicked.connect(lambda: self._move_selected('up'))
        self.btn_down.clicked.connect(lambda: self._move_selected('down'))
        self.btn_bottom.clicked.connect(lambda: self._move_selected('bottom'))
        self.btn_reset_ord.clicked.connect(self._reset_order)
        self.btn_apply_fast.clicked.connect(lambda: self._emit_apply_order(recompute=False))
        self.btn_apply_replan.clicked.connect(lambda: self._emit_apply_order(recompute=True))

        self.btn_focus_seam.clicked.connect(self._on_focus_clicked)
        self.btn_preview_scan.clicked.connect(self._on_preview_clicked)
        self.btn_back_full.clicked.connect(self.full_mission_requested.emit)
        self.tree_stations.itemClicked.connect(self._on_tree_clicked)
        self.tree_stations.itemDoubleClicked.connect(self._on_tree_double_clicked)

    def load_plan(self, plan: MissionPlan) -> None:
        self.plan = plan
        self._audit_by_id = {a.seam_id: a for a in plan.reachability_audit}
        self.edited_seam_order = [a.seam_id for a in sorted(plan.reachability_audit, key=lambda x: (x.weld_order, x.seam_id))]
        self.chk_strict_order.setChecked(bool(plan.enforce_strict_seam_order))

        # 刷新工件筛选下拉框
        self.cb_wp_filter.blockSignals(True)
        self.cb_wp_filter.clear()
        self.cb_wp_filter.addItem('全部工件', 'all')
        for wid, wsum in plan.workpieces.items():
            self.cb_wp_filter.addItem(f'{wid} ({wsum.label})', wid)
        self.cb_wp_filter.blockSignals(False)

        self._refresh_seam_table()
        self._refresh_station_tree()

    def _refresh_seam_table(self) -> None:
        if self.plan is None:
            return
        cur_sid = self.selected_seam_id()
        wp_f = self.cb_wp_filter.currentData()
        st_f = self.cb_st_filter.currentData()
        q = self.ed_search.text().strip().lower()

        rows: List[tuple] = []
        for idx, sid in enumerate(self.edited_seam_order, start=1):
            a = self._audit_by_id.get(sid)
            if a is None:
                continue
            if wp_f != 'all' and a.workpiece_id != wp_f:
                continue
            if st_f == 'reachable' and a.status.value == 'unreachable':
                continue
            if st_f == 'unreachable' and a.status.value != 'unreachable':
                continue
            if q and (q not in sid.lower() and q not in a.primary_unreachable_reason_zh.lower()):
                continue
            rows.append((idx, a))

        self.tbl_seams.blockSignals(True)
        self.tbl_seams.setRowCount(len(rows))
        sel_row = -1
        for r, (ord_num, a) in enumerate(rows):
            if a.seam_id == cur_sid:
                sel_row = r
            it0 = QTableWidgetItem(f'#{ord_num}')
            it0.setData(Qt.UserRole, a.seam_id)
            it0.setTextAlignment(Qt.AlignCenter)
            it1 = QTableWidgetItem(a.seam_id)

            st_txt = {'covered': '全覆', 'partially_covered': '部分', 'unreachable': '不可达'}[a.status.value]
            it2 = QTableWidgetItem(st_txt)
            it2.setTextAlignment(Qt.AlignCenter)
            col_hex = {'covered': '#4ade80', 'partially_covered': '#fde047', 'unreachable': '#fca5a5'}[a.status.value]
            if a.primary_unreachable_reason.value == 'placement_or_self_occluded':
                col_hex = '#cbd5e1'
            elif a.primary_unreachable_reason.value == 'camera_fov_occluded':
                col_hex = '#f0abfc'
            it2.setForeground(QColor(col_hex))

            it3 = QTableWidgetItem(','.join(a.assigned_station_ids) if a.assigned_station_ids else '—')
            it4 = QTableWidgetItem(a.primary_unreachable_reason_zh)
            for c, it in enumerate((it0, it1, it2, it3, it4)):
                self.tbl_seams.setItem(r, c, it)
        self.tbl_seams.blockSignals(False)
        if sel_row >= 0:
            self.tbl_seams.selectRow(sel_row)

    def _refresh_station_tree(self) -> None:
        self.tree_stations.clear()
        if self.plan is None:
            return
        for wid, wsum in self.plan.workpieces.items():
            t_cnt = wsum.weld_task_count if wsum.weld_task_count > 0 else wsum.scan_task_count
            w_item = QTreeWidgetItem([
                f'{wid} ({wsum.station_count}站)',
                f'{wsum.capture_viewpoint_count}采/{t_cnt}焊',
                f'外露{wsum.coverage.exposed_accessible.len_pct}%',
            ])
            self.tree_stations.addTopLevelItem(w_item)
            for st in self.plan.weld_stations:
                if st.workpiece_id != wid:
                    continue
                s_item = QTreeWidgetItem([
                    f'[{st.exec_order}] {st.station_id}',
                    st.stance_zh,
                    f'{st.stability.min_tip_angle_deg}° / {st.min_fcl_clearance_mm}mm',
                ])
                s_item.setData(0, Qt.UserRole, ('station', st.station_id))
                w_item.addChild(s_item)
                if st.capture_plan is not None and st.capture_plan.planned_n > 0:
                    cp = st.capture_plan
                    c_item = QTreeWidgetItem([
                        f'📷 采集配准 ({cp.planned_n}/{cp.requested_n}点)',
                        f'特征 {cp.mean_feature_score:.2f}',
                        f'覆盖 {cp.cumulative_coverage_pct}%',
                    ])
                    c_item.setData(0, Qt.UserRole, ('station', st.station_id))
                    s_item.addChild(c_item)
                if st.weld_tasks:
                    for wt in st.weld_tasks:
                        t_item = QTreeWidgetItem([
                            f'🔥 {wt.seam_id}',
                            f'工艺#{wt.weld_order}',
                            f'{wt.weld_trajectory.num_waypoints}点({int(wt.weld_trajectory.step_arc_m*1000)}mm)',
                        ])
                        t_item.setData(0, Qt.UserRole, ('seam', wt.seam_id))
                        s_item.addChild(t_item)
                else:
                    for t in st.scan_tasks:
                        t_item = QTreeWidgetItem([
                            f'{t.seam_id}',
                            f'工艺#{t.weld_order}',
                            f'{t.scan_trajectory.num_waypoints}点({int(t.scan_trajectory.step_arc_m*1000)}mm)',
                        ])
                        t_item.setData(0, Qt.UserRole, ('seam', t.seam_id))
                        s_item.addChild(t_item)
            w_item.setExpanded(True)

    def selected_seam_id(self) -> Optional[str]:
        row = self.tbl_seams.currentRow()
        if row < 0:
            return None
        it = self.tbl_seams.item(row, 0)
        return it.data(Qt.UserRole) if it is not None else None

    def select_seam_by_id(self, seam_id: str) -> None:
        for r in range(self.tbl_seams.rowCount()):
            it = self.tbl_seams.item(r, 0)
            if it and it.data(Qt.UserRole) == seam_id:
                self.tbl_seams.selectRow(r)
                self.tbl_seams.scrollToItem(it)
                return

    def _move_selected(self, direction: str) -> None:
        sid = self.selected_seam_id()
        if not sid or sid not in self.edited_seam_order:
            return
        idx = self.edited_seam_order.index(sid)
        n = len(self.edited_seam_order)
        if direction == 'top' and idx > 0:
            self.edited_seam_order.insert(0, self.edited_seam_order.pop(idx))
        elif direction == 'up' and idx > 0:
            self.edited_seam_order[idx - 1], self.edited_seam_order[idx] = self.edited_seam_order[idx], self.edited_seam_order[idx - 1]
        elif direction == 'down' and idx < n - 1:
            self.edited_seam_order[idx + 1], self.edited_seam_order[idx] = self.edited_seam_order[idx], self.edited_seam_order[idx + 1]
        elif direction == 'bottom' and idx < n - 1:
            self.edited_seam_order.append(self.edited_seam_order.pop(idx))
        self._refresh_seam_table()
        self.select_seam_by_id(sid)

    def _reset_order(self) -> None:
        if not self.plan:
            return
        self.edited_seam_order = sorted(self._audit_by_id.keys())
        self._refresh_seam_table()

    def _emit_apply_order(self, recompute: bool) -> None:
        if not self.edited_seam_order:
            return
        req = SeamOrderUpdateRequest(
            seam_order=list(self.edited_seam_order),
            enforce_strict_seam_order=self.chk_strict_order.isChecked(),
            recompute_stations=recompute,
        )
        self.apply_seam_order_requested.emit(req)

    def _on_table_selection(self) -> None:
        sid = self.selected_seam_id()
        if sid:
            aud = self._audit_by_id.get(sid)
            if aud is not None:
                st_zh = {'covered': '全覆', 'partially_covered': '部分覆盖', 'unreachable': '不可达'}[aud.status.value]
                self.lbl_sel_seam_banner.setText(
                    f'✓ 已选中焊缝：{sid}  |  工艺#{aud.weld_order}  |  {st_zh}'
                )
            else:
                self.lbl_sel_seam_banner.setText(f'✓ 已选中焊缝：{sid}')
            self.lbl_sel_seam_banner.setStyleSheet(
                'padding: 5px 8px; border-radius: 4px; background-color: #172554; '
                'border: 1px solid #38bdf8; color: #e0f2fe; font-weight: 700; font-size: 11px;'
            )
            self.seam_selected.emit(sid)
        else:
            self.lbl_sel_seam_banner.setText('当前未选中焊缝（单击选中并在 3D 高亮，双击预览该缝）')
            self.lbl_sel_seam_banner.setStyleSheet(
                'padding: 5px 8px; border-radius: 4px; background-color: #162238; '
                'border: 1px solid #334155; color: #94a3b8; font-size: 11px;'
            )

    def _on_table_double_click(self, row: int, _col: int) -> None:
        it = self.tbl_seams.item(row, 0)
        if it:
            self.preview_seam_requested.emit(it.data(Qt.UserRole))

    def _on_focus_clicked(self) -> None:
        sid = self.selected_seam_id()
        if sid:
            self.focus_seam_requested.emit(sid)

    def _on_preview_clicked(self) -> None:
        sid = self.selected_seam_id()
        if sid:
            self.preview_seam_requested.emit(sid)

    def _on_tree_clicked(self, item: QTreeWidgetItem, _col: int) -> None:
        tag = item.data(0, Qt.UserRole)
        if not tag:
            return
        kind, val = tag
        if kind == 'station':
            self.station_selected.emit(val)
        elif kind == 'seam':
            self.seam_selected.emit(val)

    def _on_tree_double_clicked(self, item: QTreeWidgetItem, _col: int) -> None:
        tag = item.data(0, Qt.UserRole)
        if tag and tag[0] == 'seam':
            self.preview_seam_requested.emit(tag[1])


class RightInspectorPanel(QWidget):
    """右侧重心仪表、实时扫描遥测、不可达诊断、双口径覆盖对比与单/多工件调参面板。"""

    replan_submitted = Signal(object)  # ReplanRequest

    def __init__(self, parent=None):
        super().__init__(parent)
        self.plan: Optional[MissionPlan] = None
        self.default_cfg: Optional[Dict[str, Any]] = None
        self.wp_checkboxes: Dict[str, QCheckBox] = {}

        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        self.tabs = QTabWidget()
        lay.addWidget(self.tabs)

        # ---- Tab 1: 重心稳定与诊断 ----
        t_mon = QScrollArea()
        t_mon.setWidgetResizable(True)
        mon_w = QWidget()
        ml = QVBoxLayout(mon_w)
        ml.setSpacing(8)

        com_box = QGroupBox('整机 3D 重心稳定性监控（84.6 kg 实机口径）')
        cl = QVBoxLayout(com_box)
        self.lbl_com_badge = QLabel('● STABLE（稳定）')
        self.lbl_com_badge.setAlignment(Qt.AlignCenter)
        self.lbl_com_badge.setStyleSheet('font-size:15px; font-weight:700; padding:6px; border-radius:6px; background:#14532d; color:#86efac;')
        cl.addWidget(self.lbl_com_badge)

        cf = QFormLayout()
        self.lbl_stance = QLabel('—')
        self.lbl_com_z = QLabel('—')
        self.lbl_margin = QLabel('—')
        self.lbl_tip = QLabel('—')
        cf.addRow('当前站姿:', self.lbl_stance)
        cf.addRow('质心高度 CoM_z:', self.lbl_com_z)
        cf.addRow('支撑多边形裕度:', self.lbl_margin)
        cf.addRow('抗倾覆稳定角:', self.lbl_tip)
        cl.addLayout(cf)

        self.pb_tip = QProgressBar()
        self.pb_tip.setRange(0, 50)
        self.pb_tip.setFormat('稳定角 %v° (门禁 19° / 警戒 21°)')
        cl.addWidget(self.pb_tip)
        ml.addWidget(com_box)

        scan_box = QGroupBox('三阶段实时遥测（主基准: workpiece_frame）')
        sf = QFormLayout(scan_box)
        self.lbl_phase = QLabel('—')
        self.lbl_task = QLabel('—')
        self.lbl_fcl = QLabel('—')
        self.lbl_sen_pose = QLabel('—')
        self.lbl_sen_pose.setWordWrap(True)
        self.lbl_joints = QLabel('—')
        self.lbl_joints.setWordWrap(True)
        self.lbl_weld_conc = QLabel('—')
        self.lbl_weld_conc.setWordWrap(True)
        sf.addRow('当前阶段:', self.lbl_phase)
        sf.addRow('站位 / 任务:', self.lbl_task)
        sf.addRow('最小 FCL 间隙:', self.lbl_fcl)
        sf.addRow('相机 / TCP 位姿:', self.lbl_sen_pose)
        sf.addRow('Zu7 关节角 (度):', self.lbl_joints)
        sf.addRow('采集 / 焊接详情:', self.lbl_weld_conc)
        ml.addWidget(scan_box)

        diag_box = QGroupBox('选中焊缝可达性与不可达归因诊断')
        df = QFormLayout(diag_box)
        self.lbl_d_seam = QLabel('请在左侧或 3D 右键点击焊缝')
        self.lbl_d_status = QLabel('—')
        self.lbl_d_dual = QLabel('—')
        self.lbl_d_len = QLabel('—')
        self.lbl_d_reason = QLabel('—')
        self.lbl_d_reason.setWordWrap(True)
        df.addRow('焊缝 ID / 工艺序:', self.lbl_d_seam)
        df.addRow('覆盖状态:', self.lbl_d_status)
        df.addRow('双重可达判定:', self.lbl_d_dual)
        df.addRow('已覆 / 外露 / 总长:', self.lbl_d_len)
        df.addRow('不可达主因与明细:', self.lbl_d_reason)
        ml.addWidget(diag_box)
        ml.addStretch(1)
        t_mon.setWidget(mon_w)
        self.tabs.addTab(t_mon, '重心与诊断')

        # ---- Tab 2: 双口径覆盖率与前后对比 ----
        t_cov = QScrollArea()
        t_cov.setWidgetResizable(True)
        cov_w = QWidget()
        vl = QVBoxLayout(cov_w)
        vl.setSpacing(8)

        cov_box = QGroupBox('双口径覆盖率总览')
        cf2 = QFormLayout(cov_box)
        self.lbl_cov_exp_len = QLabel('—')
        self.lbl_cov_exp_seam = QLabel('—')
        self.lbl_cov_all_len = QLabel('—')
        self.lbl_cov_all_seam = QLabel('—')
        self.lbl_totals = QLabel('—')
        self.lbl_gates = QLabel('—')
        self.lbl_gates.setWordWrap(True)
        cf2.addRow('外露可接近 · 长度:', self.lbl_cov_exp_len)
        cf2.addRow('外露可接近 · 整缝:', self.lbl_cov_exp_seam)
        cf2.addRow('全量标注 · 长度:', self.lbl_cov_all_len)
        cf2.addRow('全量标注 · 整缝:', self.lbl_cov_all_seam)
        cf2.addRow('站位 / 任务 / 路程:', self.lbl_totals)
        cf2.addRow('安全硬门禁:', self.lbl_gates)
        vl.addWidget(cov_box)

        wp_rep_box = QGroupBox('分工件覆盖与作业报告（按当前多工件顺序）')
        wr_l = QVBoxLayout(wp_rep_box)
        self.tbl_wp_report = QTableWidget(0, 6)
        self.tbl_wp_report.setHorizontalHeaderLabels(['工件', '站/采/焊', '外露长度', '外露整缝', '全量长度', '主要受限'])
        self.tbl_wp_report.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tbl_wp_report.setSelectionBehavior(QTableWidget.SelectRows)
        self.tbl_wp_report.setSelectionMode(QTableWidget.SingleSelection)
        self.tbl_wp_report.setAlternatingRowColors(True)
        self.tbl_wp_report.setMouseTracking(True)
        self.tbl_wp_report.viewport().setMouseTracking(True)
        self.tbl_wp_report.setCursor(Qt.PointingHandCursor)
        self.tbl_wp_report.verticalHeader().setVisible(False)
        self.tbl_wp_report.verticalHeader().setDefaultSectionSize(28)
        self.tbl_wp_report.setMinimumHeight(92)
        self.tbl_wp_report.setMaximumHeight(165)
        wrh = self.tbl_wp_report.horizontalHeader()
        wrh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        wrh.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        wrh.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        wrh.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        wrh.setSectionResizeMode(4, QHeaderView.ResizeToContents)
        wrh.setSectionResizeMode(5, QHeaderView.Stretch)
        wr_l.addWidget(self.tbl_wp_report)
        vl.addWidget(wp_rep_box)

        r_box = QGroupBox('7 类不可达原因统计')
        self.lbl_reasons = QLabel('—')
        self.lbl_reasons.setWordWrap(True)
        r_lay = QVBoxLayout(r_box)
        r_lay.addWidget(self.lbl_reasons)
        vl.addWidget(r_box)

        cmp_box = QGroupBox('调参前后对比')
        self.lbl_compare = QLabel('调整右侧参数并提交重算后，将在此显示与基准方案的差值对比。')
        self.lbl_compare.setWordWrap(True)
        cmp_l = QVBoxLayout(cmp_box)
        cmp_l.addWidget(self.lbl_compare)
        vl.addWidget(cmp_box)
        vl.addStretch(1)
        t_cov.setWidget(cov_w)
        self.tabs.addTab(t_cov, '覆盖与对比')

        # ---- Tab 3: 单/多工件与参数重算 ----
        t_cfg = QScrollArea()
        t_cfg.setWidgetResizable(True)
        cfg_w = QWidget()
        pl = QVBoxLayout(cfg_w)
        pl.setSpacing(8)

        wp_box = QGroupBox('参与本次仿真的工件（支持单工件或多工件）')
        self.wp_chk_layout = QVBoxLayout(wp_box)
        pl.addWidget(wp_box)

        place_box = QGroupBox('工件离线摆放微调（随动压块自动联动）')
        pf = QFormLayout(place_box)
        self.cb_adj_wp = QComboBox()
        self.sp_z_h = QDoubleSpinBox()
        self.sp_z_h.setRange(0.20, 0.90)
        self.sp_z_h.setSingleStep(0.05)
        self.sp_z_h.setValue(0.45)
        self.sp_z_h.setSuffix(' m')
        self.sp_dx = QDoubleSpinBox()
        self.sp_dx.setRange(-1.0, 1.0)
        self.sp_dx.setSingleStep(0.05)
        self.sp_dx.setSuffix(' m')
        self.sp_dy = QDoubleSpinBox()
        self.sp_dy.setRange(-1.0, 1.0)
        self.sp_dy.setSingleStep(0.05)
        self.sp_dy.setSuffix(' m')
        pf.addRow('调节目标工件:', self.cb_adj_wp)
        pf.addRow('工装台面高度 Z:', self.sp_z_h)
        pf.addRow('X 平移增量 ΔX:', self.sp_dx)
        pf.addRow('Y 平移增量 ΔY:', self.sp_dy)
        pl.addWidget(place_box)

        opt_box = QGroupBox('三阶段规划参数（采集点位数 n 与焊接轨迹）')
        of = QFormLayout(opt_box)
        self.sp_capture_n = QSpinBox()
        self.sp_capture_n.setRange(1, 12)
        self.sp_capture_n.setValue(4)
        self.sp_capture_n.setSuffix(' 点 / 站')
        self.sp_capture_n.setToolTip('阶段二：每个焊接站位选取的高工件覆盖率、高几何特征点云采集配准点位数 n')
        self.sp_weld_step_mm = QDoubleSpinBox()
        self.sp_weld_step_mm.setRange(5.0, 50.0)
        self.sp_weld_step_mm.setSingleStep(5.0)
        self.sp_weld_step_mm.setValue(10.0)
        self.sp_weld_step_mm.setSuffix(' mm')
        self.chk_fov_hard = QCheckBox('开启相机视野无遮挡硬约束（默认开）')
        self.chk_fov_hard.setChecked(True)
        self.cb_stances = QComboBox()
        self.cb_stances.addItem('五档多站姿择优 (推荐)', ['stand', 'lean_fwd', 'crouch', 'crouch_lean', 'kneel'])
        self.cb_stances.addItem('仅固定常规站立 (stand 对照)', ['stand'])
        self.sp_step_mm = QDoubleSpinBox()
        self.sp_step_mm.setRange(5.0, 50.0)
        self.sp_step_mm.setSingleStep(5.0)
        self.sp_step_mm.setValue(10.0)
        self.sp_step_mm.setSuffix(' mm')
        self.sp_standoff_mm = QDoubleSpinBox()
        self.sp_standoff_mm.setRange(135.0, 240.0)
        self.sp_standoff_mm.setSingleStep(5.0)
        self.sp_standoff_mm.setValue(215.0)
        self.sp_standoff_mm.setSuffix(' mm')
        self.cb_quality = QComboBox()
        self.cb_quality.addItem('快速对比档（约 20~40 s）', PlannerQuality.FAST_PREVIEW)
        self.cb_quality.addItem('全精度交付档（约 2~5 min）', PlannerQuality.FULL_PRECISION)
        of.addRow('每站采集点位数 n:', self.sp_capture_n)
        of.addRow('焊接轨迹等弧长步距:', self.sp_weld_step_mm)
        of.addRow(self.chk_fov_hard)
        of.addRow('机器狗站姿策略:', self.cb_stances)
        of.addRow('求解精度档位:', self.cb_quality)
        pl.addWidget(opt_box)

        mgn_box = QGroupBox('安全裕度门禁（可实时调节并重算）')
        mf = QFormLayout(mgn_box)
        self.sp_fcl_clr_mm = QDoubleSpinBox()
        self.sp_fcl_clr_mm.setRange(1.0, 30.0)
        self.sp_fcl_clr_mm.setSingleStep(0.5)
        self.sp_fcl_clr_mm.setDecimals(1)
        self.sp_fcl_clr_mm.setValue(4.0)
        self.sp_fcl_clr_mm.setSuffix(' mm')
        self.sp_tip_ang_deg = QDoubleSpinBox()
        self.sp_tip_ang_deg.setRange(10.0, 35.0)
        self.sp_tip_ang_deg.setSingleStep(0.5)
        self.sp_tip_ang_deg.setDecimals(1)
        self.sp_tip_ang_deg.setValue(19.0)
        self.sp_tip_ang_deg.setSuffix(' °')
        self.sp_com_mgn_mm = QDoubleSpinBox()
        self.sp_com_mgn_mm.setRange(20.0, 200.0)
        self.sp_com_mgn_mm.setSingleStep(5.0)
        self.sp_com_mgn_mm.setDecimals(0)
        self.sp_com_mgn_mm.setValue(80.0)
        self.sp_com_mgn_mm.setSuffix(' mm')
        self.sp_lim_mgn_deg = QDoubleSpinBox()
        self.sp_lim_mgn_deg.setRange(1.0, 20.0)
        self.sp_lim_mgn_deg.setSingleStep(0.5)
        self.sp_lim_mgn_deg.setDecimals(1)
        self.sp_lim_mgn_deg.setValue(5.0)
        self.sp_lim_mgn_deg.setSuffix(' °')
        self.sp_dog_safe_r = QDoubleSpinBox()
        self.sp_dog_safe_r.setRange(0.35, 0.90)
        self.sp_dog_safe_r.setSingleStep(0.02)
        self.sp_dog_safe_r.setDecimals(2)
        self.sp_dog_safe_r.setValue(0.58)
        self.sp_dog_safe_r.setSuffix(' m')
        mf.addRow('FCL 最小碰撞间隙:', self.sp_fcl_clr_mm)
        mf.addRow('最小抗倾覆稳定角:', self.sp_tip_ang_deg)
        mf.addRow('质心多边形最小裕度:', self.sp_com_mgn_mm)
        mf.addRow('关节软限位安全裕度:', self.sp_lim_mgn_deg)
        mf.addRow('机器狗 2D 避障半径:', self.sp_dog_safe_r)
        pl.addWidget(mgn_box)

        self.btn_replan = QPushButton('提交后端异步重算并对比')
        self.btn_replan.setObjectName('primaryBtn')
        self.btn_replan.setMinimumHeight(36)
        pl.addWidget(self.btn_replan)
        pl.addStretch(1)
        t_cfg.setWidget(cfg_w)
        self.tabs.addTab(t_cfg, '参数重算')

        # ---- Tab 4: 资产与场景（硬件/工件/环境 CAD 上传、替换与 6-DoF 实时调位） ----
        self.workspace_panel = WorkspaceAssetsPanel()
        self.tabs.addTab(self.workspace_panel, '资产与场景')

        self.btn_replan.clicked.connect(self._on_replan_clicked)
        self.sp_dog_safe_r.valueChanged.connect(lambda v: self.workspace_panel.set_dog_min_gap_m(float(v)))

    def get_margin_params(self) -> Dict[str, float]:
        """读取当前用户在 UI 设定的 5 项安全裕度参数。"""
        return {
            'min_fcl_clearance_mm': round(float(self.sp_fcl_clr_mm.value()), 2),
            'min_tip_angle_deg': round(float(self.sp_tip_ang_deg.value()), 2),
            'min_com_margin_m': round(float(self.sp_com_mgn_mm.value()) / 1000.0, 4),
            'min_limit_margin_deg': round(float(self.sp_lim_mgn_deg.value()), 2),
            'dog_safe_radius_m': round(float(self.sp_dog_safe_r.value()), 3),
        }

    def load_default_config(self, cfg: Dict[str, Any]) -> None:
        self.default_cfg = cfg
        # 重建工件勾选框（按当前多工件顺序排列，支持单选或多选）
        while self.wp_chk_layout.count():
            item = self.wp_chk_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.wp_checkboxes.clear()
        self.cb_adj_wp.clear()

        wps = cfg.get('scene', {}).get('workpieces', {})
        order_list = list(cfg.get('scene', {}).get('workpiece_order', list(wps.keys())))
        default_order = set(order_list)
        ordered_wids = [w for w in order_list if w in wps] + [w for w in wps.keys() if w not in order_list]
        for idx_w, wid in enumerate(ordered_wids, start=1):
            winfo = wps[wid]
            chk = QCheckBox(f"#{idx_w} {wid} — {winfo.get('label', wid)}")
            chk.setChecked(wid in default_order)
            chk.setCursor(Qt.PointingHandCursor)
            self.wp_chk_layout.addWidget(chk)
            self.wp_checkboxes[wid] = chk
            self.cb_adj_wp.addItem(wid, wid)

        rc = cfg.get('registration_capture', {})
        if 'num_viewpoints' in rc:
            self.sp_capture_n.setValue(max(1, min(12, int(rc['num_viewpoints']))))
        w_step = cfg.get('welding_process', {}).get('defaults', {}).get('weld_step_m', 0.010)
        self.sp_weld_step_mm.setValue(round(float(w_step) * 1000.0, 1))

        # 同步 5 项安全裕度默认值
        col_c = cfg.get('collision', {})
        stb_c = cfg.get('stability', {})
        arm_c = cfg.get('arm_model', {})
        self.sp_fcl_clr_mm.setValue(float(col_c.get('min_fcl_clearance_mm', 4.0)))
        self.sp_tip_ang_deg.setValue(float(stb_c.get('weld_scan_min_tip_angle_deg', 19.0)))
        self.sp_com_mgn_mm.setValue(round(float(stb_c.get('weld_scan_min_margin_m', 0.08)) * 1000.0, 1))
        self.sp_lim_mgn_deg.setValue(float(arm_c.get('min_limit_margin_deg', 5.0)))
        dog_r = float(col_c.get('dog_safe_radius_m', 0.58))
        self.sp_dog_safe_r.setValue(dog_r)
        self.workspace_panel.set_dog_min_gap_m(dog_r)

    def load_plan(self, plan: MissionPlan) -> None:
        self.plan = plan
        m = plan.metadata
        c = m.overall_coverage
        t = m.mission_totals
        v = m.verification

        # 同步单/多工件勾选状态
        for wid, chk in self.wp_checkboxes.items():
            chk.setChecked(wid in m.active_workpieces)

        self.lbl_cov_exp_len.setText(
            f"<b>{c.exposed_accessible.len_pct}%</b> ({c.exposed_accessible.covered_len_m:.3f}/{c.exposed_accessible.total_len_m:.3f} m)"
        )
        self.lbl_cov_exp_seam.setText(
            f"<b>{c.exposed_accessible.full_seam_pct}%</b> ({c.exposed_accessible.full_seams}/{c.exposed_accessible.total_seams} 条)"
        )
        self.lbl_cov_all_len.setText(
            f"{c.all_annotated.len_pct}% ({c.all_annotated.covered_len_m:.3f}/{c.all_annotated.total_len_m:.3f} m)"
        )
        self.lbl_cov_all_seam.setText(
            f"{c.all_annotated.full_seam_pct}% ({c.all_annotated.full_seams}/{c.all_annotated.total_seams} 条)"
        )
        cap_n_tot = t.get('capture_viewpoints', 0)
        cap_cov = t.get('mean_capture_coverage_pct', 0.0)
        w_tot = t.get('weld_tasks', t.get('scan_tasks', 0))
        self.lbl_totals.setText(
            f"{t['weld_stations']} 站 / {cap_n_tot} 采集点(均覆 {cap_cov}%) / {w_tot} 焊段 / 转移 {t['total_transit_distance_m']} m"
        )
        self.lbl_gates.setText(
            f"碰撞={v['fcl_collisions']}(最小 {v['global_min_fcl_mm']} mm) | "
            f"越限={v['joint_limit_violations']} | 失稳={v['com_unstable_count']}(最小 {v['global_min_tip_angle_deg']}°)"
        )
        req_n_val = m.planning_params.get('capture_num_viewpoints')
        if req_n_val is not None:
            self.sp_capture_n.setValue(max(1, min(12, int(req_n_val))))
        if 'min_fcl_clearance_mm' in m.planning_params:
            self.sp_fcl_clr_mm.setValue(float(m.planning_params['min_fcl_clearance_mm']))
        if 'min_tip_angle_deg' in m.planning_params:
            t_gate = float(m.planning_params['min_tip_angle_deg'])
            self.sp_tip_ang_deg.setValue(t_gate)
            self.pb_tip.setFormat(f'稳定角 %v° (门禁 {t_gate:.1f}° / 警戒 {t_gate + 2.0:.1f}°)')
        if 'min_com_margin_m' in m.planning_params:
            self.sp_com_mgn_mm.setValue(round(float(m.planning_params['min_com_margin_m']) * 1000.0, 1))
        if 'min_limit_margin_deg' in m.planning_params:
            self.sp_lim_mgn_deg.setValue(float(m.planning_params['min_limit_margin_deg']))
        if 'dog_safe_radius_m' in m.planning_params:
            self.sp_dog_safe_r.setValue(float(m.planning_params['dog_safe_radius_m']))

        # 刷新分工件覆盖与作业报告表（严格按多工件执行顺序展示）
        wp_ids = [w for w in m.active_workpieces if w in plan.workpieces]
        self.tbl_wp_report.setRowCount(len(wp_ids))
        for r, wid in enumerate(wp_ids):
            ws = plan.workpieces[wid]
            wc = ws.coverage
            wt_cnt = ws.weld_task_count if ws.weld_task_count > 0 else ws.scan_task_count
            top_r = None
            for rk in UNREACHABLE_REASON_ORDER:
                rst = ws.unreachable_breakdown.get(rk)
                if rst and (rst.len_m > 0 or rst.seams > 0):
                    if top_r is None or rst.len_m > top_r.len_m:
                        top_r = rst
            top_str = f'{top_r.label_zh}({top_r.len_m:.2f}m)' if top_r else '全部覆盖'
            vals = [
                f'#{r + 1} {wid}',
                f'{ws.station_count}/{ws.capture_viewpoint_count}/{wt_cnt}',
                f'{wc.exposed_accessible.len_pct}%',
                f'{wc.exposed_accessible.full_seams}/{wc.exposed_accessible.total_seams} ({wc.exposed_accessible.full_seam_pct}%)',
                f'{wc.all_annotated.len_pct}%',
                top_str,
            ]
            for ci, txt in enumerate(vals):
                it = QTableWidgetItem(txt)
                if ci in (1, 2, 3, 4):
                    it.setTextAlignment(Qt.AlignCenter)
                self.tbl_wp_report.setItem(r, ci, it)

        lines = []
        for r in UNREACHABLE_REASON_ORDER:
            st = m.overall_unreachable_breakdown[r]
            lines.append(f"• {st.label_zh}: {st.seams} 缝 / {st.len_m:.3f} m / {st.pts} 点")
        self.lbl_reasons.setText('\n'.join(lines))

    def update_live_frame(self, frame: FrameState, kin_res: Dict[str, Any]) -> None:
        com = kin_res['com']
        st = com['status']
        styles = {
            'STABLE': ('● STABLE（重心稳定）', 'background:#14532d; color:#86efac;'),
            'WARN': ('▲ WARN（接近警戒线）', 'background:#78350f; color:#fde68a;'),
            'UNSTABLE': ('✖ UNSTABLE（重心失稳）', 'background:#7f1d1d; color:#fca5a5;'),
        }
        txt, css = styles.get(st, styles['STABLE'])
        self.lbl_com_badge.setText(txt)
        self.lbl_com_badge.setStyleSheet(f'font-size:15px; font-weight:700; padding:6px; border-radius:6px; {css}')

        self.lbl_stance.setText(frame.stance)
        self.lbl_com_z.setText(f"{com['com_z_m']:.3f} m")
        self.lbl_margin.setText(f"{com['d_margin_m'] * 1000.0:.1f} mm")
        self.lbl_tip.setText(f"{com['tip_angle_deg']:.2f}°")
        self.pb_tip.setValue(int(max(0, min(50, round(com['tip_angle_deg'])))))

        self.lbl_phase.setText(frame.phase_zh)
        t_str = f'{frame.station_id} / {frame.task_id} (工艺#{frame.weld_order})' if frame.task_id else frame.station_id
        self.lbl_task.setText(t_str)
        self.lbl_fcl.setText(f'{frame.fcl_clearance_mm:.2f} mm' if frame.fcl_clearance_mm < 90 else '安全（行进收臂）')

        pose_src = frame.sensor_pose_wp if frame.phase in ('CAPTURE_MOVE', 'CAPTURE_SHOT', 'FINE_SCAN', 'SCAN_DESCEND') else (frame.tcp_pose_wp or frame.sensor_pose_wp)
        if pose_src:
            tag = '相机' if (pose_src is frame.sensor_pose_wp) else '焊枪TCP'
            xyz = pose_src['xyz_m']
            rpy = [round(v * 57.2958, 1) for v in pose_src['rpy_rad']]
            self.lbl_sen_pose.setText(f'[{tag}] xyz=[{xyz[0]:.3f}, {xyz[1]:.3f}, {xyz[2]:.3f}] m\nrpy={rpy}°')
        else:
            self.lbl_sen_pose.setText('—')

        q_deg = [round(float(v) * 57.2958, 1) for v in frame.q_arm]
        self.lbl_joints.setText(str(q_deg))

        if frame.capture_view_summary:
            cv = frame.capture_view_summary
            self.lbl_weld_conc.setText(
                f"点云采集 {cv['order']}/{cv['planned_n']} (单点覆 {cv['single_coverage_pct']}% · 累计覆 {cv['cumulative_coverage_pct']}% · "
                f"特征 {cv['feature_score']:.2f} · 距 {int(cv['working_dist_m']*1000)}mm)"
            )
        elif frame.weld_reach_summary:
            wr = frame.weld_reach_summary
            if frame.weld_arc_on:
                arc_tag = '施焊中 🔥'
            elif frame.phase == 'WELD_TRANSIT':
                arc_tag = '空程过渡 ✈'
            else:
                arc_tag = '焊轨就位'
            self.lbl_weld_conc.setText(
                f"{arc_tag} (FCL≥{wr['min_fcl_clearance_mm']}mm, 稳定角≥{wr['min_tip_angle_deg']}°, "
                f"roll={wr['roll_deg']}°, wa={wr['work_angle_deg']}°)"
            )
        else:
            self.lbl_weld_conc.setText('—')

    def show_seam_diagnostic(self, aud: SeamReachabilityAudit) -> None:
        self.lbl_d_seam.setText(f'{aud.seam_id}  (工艺序 #{aud.weld_order})')
        st_zh = {'covered': '完全覆盖', 'partially_covered': '部分覆盖', 'unreachable': '不可达'}[aud.status.value]
        self.lbl_d_status.setText(f"{st_zh}  |  站位: {', '.join(aud.assigned_station_ids) or '无'}")
        self.lbl_d_dual.setText(f"焊接可达: {'是' if aud.weld_reachable else '否'}   |   扫描可达: {'是' if aud.scan_reachable else '否'}")
        self.lbl_d_len.setText(f"{aud.covered_len_m:.3f} / {aud.exposed_len_m:.3f} / {aud.total_len_m:.3f} m ({aud.covered_pts}/{aud.exposed_pts}/{aud.total_pts}点)")
        detail_parts = [f'{aud.primary_unreachable_reason_zh} ({aud.primary_unreachable_reason.value})']
        if aud.reason_counts_pts:
            detail_parts.append('点数分布: ' + ', '.join(f'{k}={v}' for k, v in aud.reason_counts_pts.items()))
        self.lbl_d_reason.setText('\n'.join(detail_parts))

    def show_comparison(self, cmp: PlanComparisonResponse) -> None:
        def _fmt(v: float, unit: str = '') -> str:
            sign = '+' if v > 0 else ''
            return f'{sign}{v}{unit}'

        lines = [
            f"基准: {cmp.base_plan_id} ({','.join(cmp.base_workpieces)})",
            f"目标: {cmp.target_plan_id} ({','.join(cmp.target_workpieces)})",
            f"• 焊接站位变化: {_fmt(cmp.delta_stations, ' 站')} | 扫描段: {_fmt(cmp.delta_scan_tasks)}",
            f"• 外露长度覆盖: {_fmt(cmp.delta_exposed_len_pct, '%')} (现 {cmp.target_summary['exposed_len_pct']}%)",
            f"• 外露整缝覆盖: {_fmt(cmp.delta_exposed_full_seam_pct, '%')}",
            f"• 全量长度覆盖: {_fmt(cmp.delta_all_len_pct, '%')} (现 {cmp.target_summary['all_len_pct']}%)",
            f"• 转移路程变化: {_fmt(cmp.delta_transit_distance_m, ' m')}",
        ]
        if cmp.per_workpiece_deltas:
            lines.append('--- 分工件变化 ---')
            for wid, d in cmp.per_workpiece_deltas.items():
                lines.append(
                    f"• {wid}: 外露长度 {_fmt(d['delta_exposed_len_pct'], '%')} (现 {d['target_exposed_len_pct']}%) | "
                    f"外露整缝 {_fmt(d['delta_exposed_full_seam_pct'], '%')} | "
                    f"站 {_fmt(d['delta_stations'])} / 焊段 {_fmt(d['delta_weld_tasks'])}"
                )
        self.lbl_compare.setText('\n'.join(lines))
        self.tabs.setCurrentIndex(1)

    def _on_replan_clicked(self) -> None:
        selected_wps = [wid for wid, chk in self.wp_checkboxes.items() if chk.isChecked()]
        if not selected_wps:
            selected_wps = list(self.wp_checkboxes.keys())[:1]

        adj_wid = self.cb_adj_wp.currentData()
        overrides = {}
        if adj_wid and self.default_cfg:
            base_xyz = list(self.default_cfg['scene']['workpieces'][adj_wid]['T_map_workpiece']['xyz_m'])
            new_xyz = [
                base_xyz[0] + float(self.sp_dx.value()),
                base_xyz[1] + float(self.sp_dy.value()),
                float(self.sp_z_h.value()),
            ]
            overrides[adj_wid] = WorkpiecePlacementOverride(workpiece_id=adj_wid, xyz_m=new_xyz)

        mgn = self.get_margin_params()
        req = ReplanRequest(
            active_workpieces=selected_wps,
            workpiece_overrides=overrides,
            fov_hard_constraint=self.chk_fov_hard.isChecked(),
            enabled_stances=list(self.cb_stances.currentData()),
            capture_num_viewpoints=int(self.sp_capture_n.value()),
            weld_step_m=round(float(self.sp_weld_step_mm.value()) / 1000.0, 4),
            min_fcl_clearance_mm=mgn['min_fcl_clearance_mm'],
            min_tip_angle_deg=mgn['min_tip_angle_deg'],
            min_com_margin_m=mgn['min_com_margin_m'],
            min_limit_margin_deg=mgn['min_limit_margin_deg'],
            dog_safe_radius_m=mgn['dog_safe_radius_m'],
            quality=self.cb_quality.currentData(),
            base_plan_id=self.plan.metadata.plan_id if self.plan else None,
            note=f"UI 调参重算 ({','.join(selected_wps)}, n={int(self.sp_capture_n.value())}, FCL≥{mgn['min_fcl_clearance_mm']}mm)",
        )
        self.replan_submitted.emit(req)
