"""
================================================================================
文件：shared/mission_models.py
用途：定义三阶段离线规划任务包强类型 Schema：
  - 阶段一：机器狗焊接站位、五档站姿与站间 2D 避障路径；
  - 阶段二：每站 n 个高覆盖/高特征点云采集配准点位与无碰机械臂过渡轨迹；
  - 阶段三：每站按工艺顺序执行的机械臂连续焊接轨迹（approach / weld / retract）。
核心约束：
  1. 所有机器狗站位、采集点位与焊接轨迹均以 workpiece_frame 为主基准；
  2. 工件元数据附带 T_map_workpiece 及 map 系冗余坐标以便仿真校验；
  3. 对外交付精简版 JSON 由 core/handoff_export.py 生成（仅保留必要参数并附带参数注释）；
  4. 支持单工件或多工件、显式焊缝先后顺序（weld_order / priority）与 7 类不可达归因。
================================================================================
"""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from .enums import CoMStatus, ScanMode, SeamStatus, StanceMode, UnreachableReason


class Pose6D(BaseModel):
    """6-DoF 刚体位姿（同时提供固定轴 XYZ 欧拉角与四元数，消除姿态歧义）。"""

    xyz_m: List[float] = Field(..., min_length=3, max_length=3, description='位置 [x, y, z] (m)')
    rpy_rad: List[float] = Field(..., min_length=3, max_length=3, description='固定轴 XYZ 欧拉角 [rx, ry, rz] (rad)')
    quat_xyzw: List[float] = Field(..., min_length=4, max_length=4, description='单位四元数 [qx, qy, qz, qw]')


class Transform3D(BaseModel):
    """刚体坐标系变换 T_map_workpiece。"""

    xyz_m: List[float] = Field(..., min_length=3, max_length=3)
    rpy_deg: List[float] = Field(..., min_length=3, max_length=3)
    matrix_4x4: List[List[float]] = Field(..., min_length=4, max_length=4)


class ArmScanKeyPose(BaseModel):
    """机械臂精配准扫描关键位姿（ready / scan_start / scan_end / retreat）。"""

    sensor_pose_wp: Pose6D = Field(..., description='工件系下 IL-PF170 传感器参考位姿（主基准）')
    tcp_pose_wp: Pose6D = Field(..., description='工件系下焊枪 TCP 位姿（主基准）')
    sensor_pose_map: Pose6D = Field(..., description='map 系传感器冗余核验位姿')
    tcp_pose_map: Pose6D = Field(..., description='map 系焊枪 TCP 冗余核验位姿')
    q_rad: List[float] = Field(..., min_length=6, max_length=6, description='JAKA Zu7 关节角 (rad)')
    q_deg: List[float] = Field(..., min_length=6, max_length=6, description='JAKA Zu7 关节角 (度)')
    fcl_clearance_mm: float = Field(..., description='全量碰撞检测最小安全间隙 (mm)')
    fov_visible: bool = Field(..., description='IL-PF170 激光扇面是否无遮挡')
    tip_angle_deg: float = Field(..., description='当前姿态整机抗倾覆稳定角 (度)')


class ScanKeyPoses(BaseModel):
    """单条焊缝/焊段精配准扫描 4 个标准关键点位。"""

    ready_pose: ArmScanKeyPose
    scan_start: ArmScanKeyPose
    scan_end: ArmScanKeyPose
    retreat_pose: ArmScanKeyPose


class ScanWaypoint(BaseModel):
    """等弧长采样的精配准扫描轨迹路点（默认步距 10 mm）。"""

    s_m: float = Field(..., ge=0.0, description='沿扫描曲线累计弧长 (m)')
    seam_pt_wp_m: List[float] = Field(..., min_length=3, max_length=3, description='激光焦点对应的工件系焊缝目标点 (m)')
    seam_pt_map_m: List[float] = Field(..., min_length=3, max_length=3, description='map 系焊缝目标点 (m)')
    sensor_pose_wp: Pose6D
    tcp_pose_wp: Pose6D
    sensor_pose_map: Pose6D
    tcp_pose_map: Pose6D
    q_rad: List[float] = Field(..., min_length=6, max_length=6)
    q_deg: List[float] = Field(..., min_length=6, max_length=6)
    fcl_clearance_mm: float
    fov_visible: bool
    tip_angle_deg: float


class ScanTrajectory(BaseModel):
    """连续扫描轨迹数据（预留离散关键帧槽位 keyframes_reserved）。"""

    step_arc_m: float
    standoff_m: float
    overrun_m: float
    estimated_duration_sec: float
    num_waypoints: int
    waypoints: List[ScanWaypoint]
    keyframes_reserved: List[ArmScanKeyPose] = Field(
        default_factory=list,
        description='预留字段：当 scan_mode == keyframe_snapshots 时填充离散拍照关键位',
    )


class WeldReachabilityConclusion(BaseModel):
    """焊接可达性判定结论与安全裕度（严禁包含实机焊接执行轨迹）。"""

    reachable: bool
    min_fcl_clearance_mm: float
    min_tip_angle_deg: float
    min_margin_m: float
    min_limit_margin_deg: float
    min_singularity_sv: float
    roll_deg: float
    work_angle_deg: float
    travel_angle_deg: float = 0.0
    note: str = '仅含焊接可达性结论与安全裕度，不含实机焊接执行轨迹'


class SeamScanTask(BaseModel):
    """单站内针对一条焊缝/焊段的精配准扫描任务。"""

    task_id: str
    exec_order: int = Field(..., ge=1, description='站内执行序号（从 1 开始）')
    global_exec_order: int = Field(..., ge=1, description='全局扫描任务序号（从 1 开始）')
    weld_order: int = Field(..., ge=1, description='工艺焊缝顺序号（用户编排或默认顺序）')
    priority: int = Field(default=100, description='工艺优先级数值（越小越靠前）')
    seam_id: str
    workpiece_id: str
    workpiece_frame: str
    scan_mode: ScanMode = ScanMode.LINE_CONTINUOUS
    is_segmented: bool = False
    segment_index: int = 1
    covered_pt_indices: List[int] = Field(default_factory=list)
    covered_length_m: float
    overlap_length_m: float = 0.0
    pose_convention: str = 'extrinsic_xyz_rpy_rad_plus_xyzw_quat'
    key_poses: ScanKeyPoses
    scan_trajectory: ScanTrajectory
    weld_reachability: WeldReachabilityConclusion


class BodyPoseDetail(BaseModel):
    """机器狗机身 3-DoF 姿态与支撑多边形半宽细节。"""

    z_m: float
    pitch_rad: float
    roll_rad: float
    poly_half_x_m: float
    poly_half_y_m: float


class StationStabilitySummary(BaseModel):
    """单站整机 3D 质心稳定指标摘要。"""

    min_tip_angle_deg: float
    min_margin_m: float
    mean_com_z_m: float
    status: CoMStatus


class CaptureViewpoint(BaseModel):
    """阶段二：单个高工件覆盖率、高几何特征点云采集配准点位（在相机可视范围内）。"""

    view_id: str = Field(..., description='采集点位唯一 ID，如 W1-S1-CAP1')
    order: int = Field(..., ge=1, description='站内采集顺序（从 1 开始）')
    camera_pose_wp: Pose6D = Field(..., description='工件系下相机光心/发射窗位姿（主基准）')
    tcp_pose_wp: Pose6D = Field(..., description='工件系下焊枪 TCP 位姿')
    camera_pose_map: Pose6D = Field(..., description='map 系相机冗余核验位姿')
    tcp_pose_map: Pose6D = Field(..., description='map 系焊枪 TCP 冗余核验位姿')
    target_pt_wp_m: List[float] = Field(..., min_length=3, max_length=3, description='相机光轴瞄准的高特征工件目标点（工件系，m）')
    target_pt_map_m: List[float] = Field(..., min_length=3, max_length=3, description='相机光轴瞄准的高特征工件目标点（map 系，m）')
    q_rad: List[float] = Field(..., min_length=6, max_length=6, description='JAKA Zu7 关节角 (rad)')
    q_deg: List[float] = Field(..., min_length=6, max_length=6, description='JAKA Zu7 关节角 (度)')
    working_dist_m: float = Field(..., description='相机到目标特征点的观测距离 (m)')
    fcl_clearance_mm: float = Field(..., description='全量外碰+自碰最小安全间隙 (mm)')
    tip_angle_deg: float = Field(..., description='当前姿态整机抗倾覆稳定角 (度)')
    single_coverage_pct: float = Field(..., description='单视点对本站局部工件 ROI 的表面覆盖率 (%)')
    cumulative_coverage_pct: float = Field(..., description='累计至本视点的局部工件 ROI 覆盖率 (%)')
    feature_score: float = Field(..., description='可见表面几何特征显著度评分（法向/曲率突变，0~1）')
    visible_surface_pts: int = Field(..., ge=0, description='该视点无遮挡可见的工件采样点数')


class StationCapturePlan(BaseModel):
    """阶段二：单个焊接站位的 n 点位点云采集配准规划结果（含机械臂过渡轨迹）。"""

    requested_n: int = Field(..., ge=1, description='用户指定的每站采集点位数 n')
    planned_n: int = Field(..., ge=0, description='实际规划出的无碰高特征采集点位数')
    camera_fov_h_deg: float = Field(..., description='相机水平视场角 (度)')
    camera_fov_v_deg: float = Field(..., description='相机垂直视场角 (度)')
    camera_range_m: List[float] = Field(..., min_length=2, max_length=2, description='相机有效工作距离区间 [min, max] (m)')
    roi_surface_pts: int = Field(..., ge=0, description='本站局部配准 ROI 工件表面总采样点数')
    cumulative_coverage_pct: float = Field(..., description='n 个采集点位联合覆盖的局部工件表面占比 (%)')
    mean_feature_score: float = Field(..., description='n 个采集点位平均几何特征显著度 [0, 1]')
    estimated_duration_sec: float = Field(..., description='阶段二点云采集预计耗时 (s)')
    viewpoints: List[CaptureViewpoint] = Field(default_factory=list, description='按执行顺序排列的采集点位列表')
    transition_trajectory_q_rad: List[List[float]] = Field(
        default_factory=list,
        description='连接收臂位与各采集点位的无碰撞/无自碰机械臂关节空间轨迹 (rad)',
    )
    min_fcl_clearance_mm: float = Field(default=999.0, description='采集视点与过渡轨迹最小 FCL 安全间隙 (mm)')
    min_tip_angle_deg: float = Field(default=90.0, description='采集阶段最小整机抗倾覆稳定角 (度)')


class WeldWaypoint(BaseModel):
    """阶段三：机械臂焊接轨迹等弧长路点（默认步距 10 mm）。"""

    s_m: float = Field(..., ge=0.0, description='沿焊缝段累计弧长 (m)')
    seam_pt_wp_m: List[float] = Field(..., min_length=3, max_length=3, description='工件系下焊缝目标点 (m)')
    seam_pt_map_m: List[float] = Field(..., min_length=3, max_length=3, description='map 系焊缝目标点 (m)')
    tcp_pose_wp: Pose6D = Field(..., description='工件系下焊枪 TCP 位姿（主基准）')
    tcp_pose_map: Pose6D = Field(..., description='map 系焊枪 TCP 冗余核验位姿')
    q_rad: List[float] = Field(..., min_length=6, max_length=6, description='JAKA Zu7 关节角 (rad)')
    q_deg: List[float] = Field(..., min_length=6, max_length=6, description='JAKA Zu7 关节角 (度)')
    fcl_clearance_mm: float = Field(..., description='全量外碰+自碰最小安全间隙 (mm)')
    tip_angle_deg: float = Field(..., description='当前姿态整机抗倾覆稳定角 (度)')


class WeldTrajectory(BaseModel):
    """阶段三：单条焊缝/焊段的连续等弧长焊接轨迹。"""

    step_arc_m: float = Field(..., description='等弧长采样步距 (m)')
    weld_speed_m_s: float = Field(..., description='名义焊接速度 (m/s)')
    estimated_duration_sec: float = Field(..., description='预计施焊耗时 (s)')
    num_waypoints: int = Field(..., ge=0, description='焊接轨迹路点数')
    waypoints: List[WeldWaypoint] = Field(default_factory=list)


class ArmTransitTrajectory(BaseModel):
    """站内无碰撞/防失稳机械臂空程过渡轨迹（采集末点 -> 首缝、焊缝间空程移动、或末缝 -> 安全归位）。"""

    from_label: str = Field(..., description='空程起点标识（如 W1-S1-CAP4 或 W1-S1-WELD1）')
    to_label: str = Field(..., description='空程终点标识（如 W1-S1-WELD1 / W1-S1-WELD2 / HOME）')
    via_mode: str = Field(
        default='direct',
        description='过渡规划模式（direct / outer_tuck_* / tuck_turn_untuck / home_hub / rrt_connect）',
    )
    num_waypoints: int = Field(..., ge=0, description='空程过渡轨迹路点数')
    waypoints_q_rad: List[List[float]] = Field(
        default_factory=list,
        description='机械臂关节空间过渡路点 [[j1..j6], ...] (rad)',
    )
    waypoints_tcp_pose_wp: List[List[float]] = Field(
        default_factory=list,
        description='工件系下焊枪 TCP 6D 位姿序列 [[x, y, z, rx, ry, rz], ...] (m, rad)',
    )
    min_fcl_clearance_mm: float = Field(default=999.0, description='过渡全程 17 部件精确 FCL 最小间隙 (mm)')
    min_tip_angle_deg: float = Field(default=90.0, description='过渡全程最小整机抗倾覆稳定角 (度)')
    min_margin_m: float = Field(default=0.5, description='过渡全程最小支撑多边形裕度 (m)')


class WeldTask(BaseModel):
    """阶段三：单站内针对一条焊缝/焊段的完整机械臂焊接任务（空程过渡 -> 趋近 -> 施焊 -> 撤回）。"""

    task_id: str = Field(..., description='焊接任务 ID，如 W1-S1-WELD1')
    exec_order: int = Field(..., ge=1, description='站内焊接执行序号（从 1 开始）')
    global_exec_order: int = Field(..., ge=1, description='全局焊接任务序号（从 1 开始）')
    weld_order: int = Field(..., ge=1, description='工艺焊缝先后顺序号')
    priority: int = Field(default=100, description='工艺优先级数值（越小越优先）')
    seam_id: str
    workpiece_id: str
    workpiece_frame: str
    is_segmented: bool = False
    segment_index: int = 1
    covered_pt_indices: List[int] = Field(default_factory=list)
    covered_length_m: float
    overlap_length_m: float = 0.0
    wire_stickout_m: float = 0.010
    work_angle_deg: float = 0.0
    travel_angle_deg: float = 0.0
    roll_deg: float = 0.0
    approach_pose: ArmScanKeyPose = Field(..., description='焊前趋近安全位（无碰、全长喷嘴检查）')
    weld_start: ArmScanKeyPose = Field(..., description='起弧焊接起点位姿')
    weld_end: ArmScanKeyPose = Field(..., description='收弧焊接终点位姿')
    retract_pose: ArmScanKeyPose = Field(..., description='收弧撤回安全位（无碰、全长喷嘴检查）')
    weld_trajectory: WeldTrajectory = Field(..., description='等弧长连续焊接轨迹')
    transit_from_prev: Optional[ArmTransitTrajectory] = Field(
        default=None,
        description='前序姿态（阶段二末采集点 CAPn 或上一焊缝撤回位）至本焊缝趋近位的 100% 无碰撞/防失稳空程过渡轨迹',
    )
    min_fcl_clearance_mm: float = Field(..., description='全程最小 FCL 碰撞间隙 (mm)')
    min_tip_angle_deg: float = Field(..., description='全程最小整机抗倾覆稳定角 (度)')
    min_margin_m: float = Field(..., description='全程最小支撑多边形裕度 (m)')
    min_limit_margin_deg: float = Field(..., description='全程最小关节限位余量 (度)')
    min_singularity_sv: float = Field(..., description='全程最小雅可比奇异值 σ_min')


class WeldStation(BaseModel):
    """单个机器狗焊接站位（串联阶段一导航、阶段二 n 点采集配准与阶段三连续焊接轨迹）。"""

    station_id: str
    exec_order: int = Field(..., ge=1)
    workpiece_id: str
    workpiece_frame: str
    dog_pose_wp_xyyaw: List[float] = Field(..., min_length=3, max_length=3, description='工件系下机器狗站位 [x, y, yaw] (m, rad)')
    dog_pose_map_xyyaw: List[float] = Field(..., min_length=3, max_length=3, description='map 系冗余核验站位 [x, y, yaw] (m, rad)')
    stance: StanceMode
    stance_zh: str
    body_pose_detail: BodyPoseDetail
    stability: StationStabilitySummary
    min_fcl_clearance_mm: float
    scan_fov_valid_rate_pct: float = 100.0
    transit_from_prev_wp_xy: List[List[float]] = Field(default_factory=list, description='工件系下由上一站到本站的 2D 避障路径点')
    transit_from_prev_map_xy: List[List[float]] = Field(default_factory=list, description='map 系下由上一站到本站的 2D 避障路径点')
    transit_distance_m: float = 0.0
    capture_plan: Optional[StationCapturePlan] = Field(default=None, description='阶段二：本站 n 个高覆盖/高特征点云采集配准方案')
    weld_tasks: List[WeldTask] = Field(default_factory=list, description='阶段三：本站按工艺顺序执行的焊接轨迹任务列表')
    return_home_transit: Optional[ArmTransitTrajectory] = Field(
        default=None,
        description='阶段三收尾：本站末条焊缝撤回后机械臂无碰撞/防失稳折叠归位轨迹',
    )
    scan_tasks: List[SeamScanTask] = Field(default_factory=list, description='向后兼容字段：旧版逐缝扫描任务列表')


class CoverageMetrics(BaseModel):
    """单一分母口径下的整缝 / 长度 / 点数覆盖统计。"""

    full_seams: int
    total_seams: int
    full_seam_pct: float
    covered_len_m: float
    total_len_m: float
    len_pct: float
    covered_pts: int
    total_pts: int
    pt_pct: float


class DualCoverageSummary(BaseModel):
    """双分母（全量标注 vs 外露可接近）× 双颗粒度（整缝 vs 长度，附点数）统计。"""

    all_annotated: CoverageMetrics
    exposed_accessible: CoverageMetrics


class ReasonStat(BaseModel):
    """单类不可达原因的缝数、长度与点数统计。"""

    seams: int
    len_m: float
    pts: int
    label_zh: str


class ClampObstacle(BaseModel):
    """附着于工件工装台的定位压块几何。"""

    name: str
    workpiece_id: str
    center_wp_m: List[float] = Field(..., min_length=3, max_length=3)
    center_map_m: List[float] = Field(..., min_length=3, max_length=3)
    size_xyz_m: List[float] = Field(..., min_length=3, max_length=3)


class WorkpiecePlanSummary(BaseModel):
    """单个工件的摆放元数据、覆盖率与不可达归因汇总。"""

    workpiece_id: str
    label: str
    workpiece_frame: str
    body_mesh: str
    welds_mesh: str = ''
    scale: float = 1.0
    T_map_workpiece: Transform3D
    bbox_min_wp_m: List[float]
    bbox_max_wp_m: List[float]
    stand_size_xyz_m: List[float]
    clamps: List[ClampObstacle] = Field(default_factory=list)
    station_count: int
    scan_task_count: int = 0
    weld_task_count: int = 0
    capture_viewpoint_count: int = 0
    stance_breakdown: Dict[str, int] = Field(default_factory=dict)
    coverage: DualCoverageSummary
    unreachable_breakdown: Dict[str, ReasonStat] = Field(default_factory=dict)


class SeamReachabilityAudit(BaseModel):
    """逐焊缝双重可达性诊断与工艺顺序记录。"""

    workpiece_id: str
    workpiece_frame: str
    seam_id: str
    weld_order: int = Field(..., ge=1, description='当前焊缝工艺顺序号（1 为最优先）')
    priority: int = Field(default=100, description='工艺优先级数值（越小越优先）')
    total_pts: int
    exposed_pts: int
    covered_pts: int
    total_len_m: float
    exposed_len_m: float
    covered_len_m: float
    status: SeamStatus
    weld_reachable: bool
    scan_reachable: bool
    assigned_station_ids: List[str] = Field(default_factory=list)
    assigned_task_ids: List[str] = Field(default_factory=list)
    primary_unreachable_reason: UnreachableReason
    primary_unreachable_reason_zh: str
    reason_counts_pts: Dict[str, int] = Field(default_factory=dict)
    reason_len_m: Dict[str, float] = Field(default_factory=dict)
    # 逐点 3D 渲染色码：0=可达/已覆盖，1=摆放结构遮挡，2=相机视野遮挡，3=其他不可达
    point_state_codes: List[int] = Field(default_factory=list)
    pts_wp_m: List[List[float]] = Field(default_factory=list)
    pts_map_m: List[List[float]] = Field(default_factory=list)


class MissionPlanMetadata(BaseModel):
    """任务包顶层元数据、配置参数摘要与全部硬门禁自检结果。"""

    plan_id: str
    generated_at: str
    scene_id: str
    active_workpieces: List[str]
    collision_backend: str
    pipeline_elapsed_sec: float
    hardware: Dict[str, Any]
    planning_params: Dict[str, Any]
    mission_totals: Dict[str, Any]
    overall_coverage: DualCoverageSummary
    overall_unreachable_breakdown: Dict[str, ReasonStat]
    verification: Dict[str, Any]
    note: str = ''


class MissionPlan(BaseModel):
    """面向在线导航/配准/臂控团队与 Qt 演示端共用的三阶段完整离线任务包。"""

    schema_version: str = '0.2.0'
    scope_notice: str = '三阶段离线规划任务包：阶段一机器狗站位导航 -> 阶段二每站 n 个高特征点云采集配准 -> 阶段三机械臂连续焊接轨迹'
    metadata: MissionPlanMetadata
    start_pose_map_xyyaw: List[float] = Field(..., min_length=3, max_length=3)
    seam_order: List[str] = Field(default_factory=list, description='本次规划生效的焊缝先后顺序列表')
    enforce_strict_seam_order: bool = False
    workpieces: Dict[str, WorkpiecePlanSummary]
    weld_stations: List[WeldStation]
    reachability_audit: List[SeamReachabilityAudit]
    environment_obstacles_map: List[Dict[str, Any]] = Field(default_factory=list)
