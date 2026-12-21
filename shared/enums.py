"""
================================================================================
文件：shared/enums.py
用途：定义系统全部受控枚举（7 类不可达归因、扫描模式、五档站姿、重心状态、任务状态）。
说明：所有字符串枚举值与导出 JSON 及 REST API 严格一致，严禁在业务代码中写死裸字符串。
================================================================================
"""
from enum import Enum


class UnreachableReason(str, Enum):
    """7 类标准不可达原因编码（加上 none 表示完全可达）。"""

    NONE = 'none'
    PLACEMENT_OR_SELF_OCCLUDED = 'placement_or_self_occluded'
    WELD_IK_OR_REACH_FAIL = 'weld_ik_or_reach_fail'
    SCAN_IK_OR_REACH_FAIL = 'scan_ik_or_reach_fail'
    FCL_COLLISION = 'fcl_collision'
    CAMERA_FOV_OCCLUDED = 'camera_fov_occluded'
    COM_UNSTABLE = 'com_unstable'
    PROCESS_OR_MIN_SEG = 'process_or_min_seg'


# 7 类不可达原因固定统计与图表展示顺序
UNREACHABLE_REASON_ORDER = (
    UnreachableReason.PLACEMENT_OR_SELF_OCCLUDED.value,
    UnreachableReason.WELD_IK_OR_REACH_FAIL.value,
    UnreachableReason.SCAN_IK_OR_REACH_FAIL.value,
    UnreachableReason.FCL_COLLISION.value,
    UnreachableReason.CAMERA_FOV_OCCLUDED.value,
    UnreachableReason.COM_UNSTABLE.value,
    UnreachableReason.PROCESS_OR_MIN_SEG.value,
)

# 不可达原因中文展示文案（供诊断面板、HTML 报告与 JSON 审阅使用）
UNREACHABLE_REASON_ZH = {
    UnreachableReason.NONE.value: '完全可达',
    UnreachableReason.PLACEMENT_OR_SELF_OCCLUDED.value: '摆放/结构遮挡',
    UnreachableReason.WELD_IK_OR_REACH_FAIL.value: '焊接臂展/逆解不可达',
    UnreachableReason.SCAN_IK_OR_REACH_FAIL.value: '扫描臂展/逆解不可达',
    UnreachableReason.FCL_COLLISION.value: '碰撞干涉',
    UnreachableReason.CAMERA_FOV_OCCLUDED.value: '精配准相机视野遮挡',
    UnreachableReason.COM_UNSTABLE.value: '重心失稳',
    UnreachableReason.PROCESS_OR_MIN_SEG.value: '工艺/最小焊段不满足',
}


class ScanMode(str, Enum):
    """机械臂精配准扫描模式（主模式为线激光连续扫描，预留离散拍照模式）。"""

    LINE_CONTINUOUS = 'line_continuous'
    KEYFRAME_SNAPSHOTS = 'keyframe_snapshots'


class StanceMode(str, Enum):
    """Q2B / Q25 Ultra 五档机器狗站姿枚举。"""

    STAND = 'stand'
    LEAN_FWD = 'lean_fwd'
    CROUCH = 'crouch'
    CROUCH_LEAN = 'crouch_lean'
    KNEEL = 'kneel'


STANCE_ZH = {
    StanceMode.STAND.value: '常规站立',
    StanceMode.LEAN_FWD.value: '站立前倾',
    StanceMode.CROUCH.value: '匍匐低蹲',
    StanceMode.CROUCH_LEAN.value: '低蹲前倾',
    StanceMode.KNEEL.value: '跪伏低重心',
}


class CoMStatus(str, Enum):
    """整机 3D 质心抗倾覆三色稳定状态。"""

    STABLE = 'STABLE'       # 绿：满足且高于警戒线
    WARN = 'WARN'           # 黄：满足当前阶段硬门禁但接近警戒线
    UNSTABLE = 'UNSTABLE'   # 红：低于当前阶段硬门禁


class SeamStatus(str, Enum):
    """单条焊缝整体覆盖判定状态。"""

    COVERED = 'covered'
    PARTIALLY_COVERED = 'partially_covered'
    UNREACHABLE = 'unreachable'


class JobState(str, Enum):
    """服务端异步离线规划任务生命周期状态。"""

    QUEUED = 'queued'
    RUNNING = 'running'
    SUCCEEDED = 'succeeded'
    FAILED = 'failed'


class PlannerQuality(str, Enum):
    """规划求解档位：全精度基线 vs UI 现场快速对比。"""

    FULL_PRECISION = 'full_precision'
    FAST_PREVIEW = 'fast_preview'
