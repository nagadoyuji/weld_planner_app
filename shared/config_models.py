"""
================================================================================
文件：shared/config_models.py
用途：定义 FastAPI 请求/响应、参数重算、单/多工件选择、焊缝顺序编排与资产清单契约。
================================================================================
"""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from .enums import JobState, PlannerQuality, ScanMode


class WorkpiecePlacementOverride(BaseModel):
    """单个工件离线摆放位姿覆写参数（支持绝对设置或相对基准偏移）。"""

    workpiece_id: str = Field(..., description='目标工件 ID，如 wp1_p0b 或自定义上传工件 ID')
    xyz_m: Optional[List[float]] = Field(default=None, min_length=3, max_length=3, description='绝对 map 系原点 [x, y, z] (m)')
    rpy_deg: Optional[List[float]] = Field(default=None, min_length=3, max_length=3, description='绝对 map 系姿态 [r, p, y] (度)')
    xy_offset_m: Optional[List[float]] = Field(default=None, min_length=2, max_length=2, description='相对默认摆放的 XY 平移增量 [dx, dy] (m)')
    z_offset_m: Optional[float] = Field(default=None, description='相对默认工装高度的 Z 增量 dz (m)')
    scale: Optional[float] = Field(default=None, gt=0.0001, le=100.0, description='可选网格统一缩放因子')


class WorkpieceTransformUpdate(BaseModel):
    """工作区工件 6-DoF 位姿、缩放与启用状态实时更新请求。"""

    xyz_m: Optional[List[float]] = Field(default=None, min_length=3, max_length=3, description='map 系原点 [x, y, z] (m)')
    rpy_deg: Optional[List[float]] = Field(default=None, min_length=3, max_length=3, description='map 系欧拉角 [roll, pitch, yaw] (度)')
    scale: Optional[float] = Field(default=None, gt=0.0001, le=100.0, description='网格统一缩放比例（如 1.0 或 0.001）')
    enabled: Optional[bool] = Field(default=None, description='是否参与本次仿真')
    label: Optional[str] = Field(default=None, description='工件显示名称')
    stand_footprint_xy_m: Optional[List[float]] = Field(default=None, min_length=2, max_length=2, description='内缩支撑工装台平面尺寸 [Lx, Ly] (m)')


class WorkpieceOrderUpdate(BaseModel):
    """调整多工件作业先后顺序请求。"""

    workpiece_order: List[str] = Field(..., min_length=1, description='按作业先后排列的工件 ID 列表')


class EnvironmentObstacleCreateBox(BaseModel):
    """新增参数化环境障碍盒（如立柱、护栏、工装台、墙体）。"""

    obstacle_id: Optional[str] = Field(default=None, description='唯一障碍 ID（为空自动生成）')
    name: str = Field(default='环境障碍盒', description='显示名称')
    center_xyz_m: List[float] = Field(default_factory=lambda: [1.5, -1.6, 0.5], min_length=3, max_length=3, description='中心位置 [x, y, z] (m)')
    size_xyz_m: List[float] = Field(default_factory=lambda: [0.4, 0.4, 1.0], min_length=3, max_length=3, description='长宽高 [Lx, Ly, Lz] (m)')
    rpy_deg: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3, description='姿态角 [roll, pitch, yaw] (度)')
    color_hex: str = Field(default='#64748b', description='3D 显示颜色')
    enabled: bool = Field(default=True, description='是否参与 2D A* 与 3D FCL/FOV 避障')


class EnvironmentObstacleTransformUpdate(BaseModel):
    """更新环境障碍 CAD 或障碍盒的 6-DoF 位姿、缩放与启用状态。"""

    name: Optional[str] = None
    xyz_m: Optional[List[float]] = Field(default=None, min_length=3, max_length=3, description='map 系位置 [x, y, z] (m)')
    rpy_deg: Optional[List[float]] = Field(default=None, min_length=3, max_length=3, description='map 系欧拉角 [roll, pitch, yaw] (度)')
    size_xyz_m: Optional[List[float]] = Field(default=None, min_length=3, max_length=3, description='障碍盒尺寸 [Lx, Ly, Lz] (m，仅 box 类型有效)')
    scale: Optional[float] = Field(default=None, gt=0.0001, le=100.0, description='CAD 网格统一缩放比例（仅 mesh 类型有效）')
    color_hex: Optional[str] = None
    enabled: Optional[bool] = Field(default=None, description='是否启用碰撞避障')


class HardwareTransformUpdate(BaseModel):
    """硬件安装外参微调请求（机器狗装臂偏移、焊枪/相机安装位姿、机械臂自重等）。"""

    dog_to_arm_xyz_m: Optional[List[float]] = Field(default=None, min_length=3, max_length=3, description='机械臂在狗背的安装位置 [x, y, z] (m)')
    dog_to_arm_rpy_deg: Optional[List[float]] = Field(default=None, min_length=3, max_length=3, description='机械臂在狗背的安装姿态 [r, p, y] (度)')
    arm_real_total_mass_kg: Optional[float] = Field(default=None, gt=1.0, le=200.0, description='机械臂实机归一化总重 (kg)')
    torch_cad_xyz_m: Optional[List[float]] = Field(default=None, min_length=3, max_length=3, description='自定义焊枪 CAD 相对法兰偏移 (m)')
    torch_cad_rpy_deg: Optional[List[float]] = Field(default=None, min_length=3, max_length=3, description='自定义焊枪 CAD 相对法兰姿态 (度)')
    sensor_cad_xyz_m: Optional[List[float]] = Field(default=None, min_length=3, max_length=3, description='自定义相机 CAD 相对法兰偏移 (m)')
    sensor_cad_rpy_deg: Optional[List[float]] = Field(default=None, min_length=3, max_length=3, description='自定义相机 CAD 相对法兰姿态 (度)')
    sensor_standoff_m: Optional[float] = Field(default=None, ge=0.127, le=0.253, description='精配准扫描默认工作距 (m)')
    dog_cad_xyz_m: Optional[List[float]] = Field(default=None, min_length=3, max_length=3, description='自定义机器狗机身 CAD 偏置 (m)')
    dog_cad_rpy_deg: Optional[List[float]] = Field(default=None, min_length=3, max_length=3, description='自定义机器狗机身 CAD 姿态 (度)')


class CadUploadResult(BaseModel):
    """CAD 或焊缝文件上传导入响应。"""

    category: str = Field(..., description='workpiece | environment | hardware_dog | hardware_arm | hardware_torch | hardware_sensor | seams')
    item_id: str
    label: str
    mesh_path: str = ''
    seams_file: str = ''
    urdf_path: str = ''
    bbox_min_m: List[float] = Field(default_factory=list)
    bbox_max_m: List[float] = Field(default_factory=list)
    num_faces: int = 0
    seam_count: int = 0
    message: str = ''
    workspace: Dict[str, Any] = Field(default_factory=dict)


class ReplanRequest(BaseModel):
    """提交异步离线规划/参数对比重算请求（支持单工件或多工件与焊缝顺序）。"""

    scene_id: str = Field(default='p0b_e54_dual_tray', description='场景配置 ID')
    active_workpieces: Optional[List[str]] = Field(
        default=None,
        min_length=1,
        description='参与本次仿真的工件列表及作业顺序（可单选 1 个工件或多选多个工件）',
    )
    workpiece_overrides: Dict[str, WorkpiecePlacementOverride] = Field(
        default_factory=dict,
        description='按 workpiece_id 覆写的摆放位姿参数',
    )
    fov_hard_constraint: Optional[bool] = Field(default=None, description='是否将 IL-PF170 精配准视野无遮挡作为硬约束')
    enabled_stances: Optional[List[str]] = Field(default=None, min_length=1, description='允许使用的机器狗站姿列表')
    scan_mode: Optional[ScanMode] = Field(default=None, description='精配准扫描模式（兼容字段）')
    scan_step_m: Optional[float] = Field(default=None, ge=0.002, le=0.100, description='扫描轨迹等弧长采样步距 (m)')
    scan_standoff_m: Optional[float] = Field(default=None, ge=0.127, le=0.253, description='精配准扫描工作距 (m)')
    capture_num_viewpoints: Optional[int] = Field(
        default=None,
        ge=1,
        le=12,
        description='【阶段二用户输入参数 n】每站选取的高覆盖/高特征点云采集配准点位数',
    )
    weld_step_m: Optional[float] = Field(
        default=None,
        ge=0.002,
        le=0.100,
        description='【阶段三】机械臂焊接轨迹等弧长采样步距 (m)',
    )
    min_segment_length_m: Optional[float] = Field(default=None, ge=0.005, le=0.200, description='最小有效焊段长度 (m)')
    overlap_length_m: Optional[float] = Field(default=None, ge=0.0, le=0.100, description='跨站接续搭接量 (m)')
    min_fcl_clearance_mm: Optional[float] = Field(default=None, ge=1.0, le=30.0, description='17 部件精确 FCL 最小碰撞安全间隙 (mm)')
    min_tip_angle_deg: Optional[float] = Field(default=None, ge=10.0, le=35.0, description='整机 3D 重心最小抗倾覆稳定角门禁 (度)')
    min_com_margin_m: Optional[float] = Field(default=None, ge=0.02, le=0.20, description='质心投影到足端支撑多边形边界最小安全裕度 (m)')
    min_limit_margin_deg: Optional[float] = Field(default=None, ge=1.0, le=20.0, description='机械臂关节软限位安全裕度 (度)')
    dog_safe_radius_m: Optional[float] = Field(default=None, ge=0.35, le=0.90, description='机器狗 2D A* 避障与转向安全半径 (m)')
    seam_order: Optional[List[str]] = Field(
        default=None,
        description='显式指定的焊缝焊接先后顺序列表（排在越前面优先级越高）',
    )
    seam_priorities: Dict[str, int] = Field(
        default_factory=dict,
        description='按 seam_id 覆写的工艺优先级（数值越小越先执行）',
    )
    enforce_strict_seam_order: Optional[bool] = Field(
        default=None,
        description='是否开启严格跨站焊序模式（true=严禁逆序跨站；false=站内严格按序+站间按最优先缝排序）',
    )
    quality: PlannerQuality = Field(default=PlannerQuality.FULL_PRECISION, description='求解精度档位')
    base_plan_id: Optional[str] = Field(default=None, description='用于生成前后对比差值的基准 plan_id')
    note: str = Field(default='', description='本次重算备注（显示在客户端历史记录中）')


class SeamOrderUpdateRequest(BaseModel):
    """快速更新焊缝顺序请求（支持秒级重排站序/站内顺序，或触发完整重算）。"""

    seam_order: List[str] = Field(default_factory=list, description='完整或部分有序 seam_id 列表')
    seam_priorities: Dict[str, int] = Field(default_factory=dict, description='按 seam_id 指定优先级数值')
    enforce_strict_seam_order: bool = Field(default=False, description='是否严格跨站保序')
    recompute_stations: bool = Field(
        default=False,
        description='false=复用当前站位秒级重排站序与2D避障路径；true=按新工艺顺序重新执行全量选站',
    )


class HealthResponse(BaseModel):
    """服务端健康状态与运行环境摘要。"""

    status: str = 'ok'
    app_name: str = 'weld_planner_app'
    version: str = '0.1.0'
    collision_backend: str = Field(..., description='python-fcl 或 trimesh-bvh')
    asset_mode: str = Field(default='local_real', description='local_real | synthetic_demo | custom_uploaded')
    cpu_count: int
    current_plan_id: Optional[str] = None
    active_jobs: int = 0
    ros2_dependency: bool = False


class SceneSummary(BaseModel):
    """可选仿真场景摘要。"""

    scene_id: str
    scene_name: str
    available_workpieces: List[str]
    default_workpiece_order: List[str]
    workpiece_labels: Dict[str, str]
    default_config_files: Dict[str, str]


class AssetFileItem(BaseModel):
    """单个轻量化模型/资产文件清单项。"""

    rel_path: str
    size_bytes: int
    sha256: str
    category: str = Field(..., description='q2b | jaka_zu7 | workpiece | urdf | seams')


class AssetManifest(BaseModel):
    """客户端远程同步 3D 网格资产清单。"""

    total_files: int
    total_bytes: int
    files: List[AssetFileItem]


class JobStatusResponse(BaseModel):
    """异步重算任务状态与实时进度。"""

    job_id: str
    state: JobState
    progress_pct: float = Field(ge=0.0, le=100.0)
    stage: str = ''
    message: str = ''
    elapsed_sec: float = 0.0
    plan_id: Optional[str] = None
    base_plan_id: Optional[str] = None
    error: Optional[str] = None
    request_summary: Dict[str, Any] = Field(default_factory=dict)


class PlanComparisonResponse(BaseModel):
    """两次离线规划结果对比摘要（供 Qt 客户端右侧调参对比卡片展示）。"""

    base_plan_id: str
    target_plan_id: str
    base_workpieces: List[str]
    target_workpieces: List[str]
    delta_stations: int
    delta_scan_tasks: int
    delta_weld_tasks: int = 0
    delta_capture_viewpoints: int = 0
    delta_transit_distance_m: float
    delta_all_full_seam_pct: float
    delta_all_len_pct: float
    delta_exposed_full_seam_pct: float
    delta_exposed_len_pct: float
    reason_deltas_seams: Dict[str, int]
    base_summary: Dict[str, Any]
    target_summary: Dict[str, Any]
    per_workpiece_deltas: Dict[str, Dict[str, Any]] = Field(
        default_factory=dict,
        description='多工件逐工件前后覆盖率、站位与任务量对比明细',
    )
