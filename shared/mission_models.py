"""
================================================================================
文件：shared/mission_models.py
用途：定义标准化离线规划与精配准扫描任务包（mission_plan_zu7_draft.json）强类型 Schema。
核心约束：
  1. 所有机器狗站位、扫描关键位与扫描轨迹均以 workpiece_frame 为主基准导出；
  2. 工件元数据附带 T_map_workpiece 及 map 系冗余坐标以便仿真校验；
  3. 仅导出精配准扫描轨迹与焊接可达性结论（weld_reachability），不含实机焊接执行轨迹；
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


class WeldStation(BaseModel):
    """单个机器狗焊接站位（含到站精配准扫描任务列表与站间避障路径）。"""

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
    scan_fov_valid_rate_pct: float
    transit_from_prev_wp_xy: List[List[float]] = Field(default_factory=list, description='工件系下由上一站到本站的 2D 避障路径点')
    transit_from_prev_map_xy: List[List[float]] = Field(default_factory=list, description='map 系下由上一站到本站的 2D 避障路径点')
    transit_distance_m: float = 0.0
    scan_tasks: List[SeamScanTask] = Field(default_factory=list)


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
    scan_task_count: int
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
    """面向在线导航/精配准/臂控团队与 Qt 演示端共用的完整离线任务包。"""

    schema_version: str = '0.1.0-draft'
    scope_notice: str = '仅含机器狗焊接站位与到站机械臂精配准扫描规划，不含粗配准采集点位与实机焊接执行轨迹'
    metadata: MissionPlanMetadata
    start_pose_map_xyyaw: List[float] = Field(..., min_length=3, max_length=3)
    seam_order: List[str] = Field(default_factory=list, description='本次规划生效的焊缝先后顺序列表')
    enforce_strict_seam_order: bool = False
    workpieces: Dict[str, WorkpiecePlanSummary]
    weld_stations: List[WeldStation]
    reachability_audit: List[SeamReachabilityAudit]
    environment_obstacles_map: List[Dict[str, Any]] = Field(default_factory=list)
