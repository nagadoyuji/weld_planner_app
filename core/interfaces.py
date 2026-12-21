"""
================================================================================
文件：core/interfaces.py
用途：面向后续完整离线功能的轻量级抽象扩展接口（MVP 阶段保持边界清晰，不过度设计）。
预留四类插槽：
  1. HardwareAssemblyProfile：支持后续无缝替换机器狗 / 机械臂 / 焊枪 / 精配准相机；
  2. WorkpieceSceneProvider：支持后续导入任意新工件 CAD/STL、焊缝与环境障碍；
  3. ProcessRuleResolver：通过 seam_id 解耦焊缝几何与焊接工艺参数/焊序；
  4. WeldTrajectorySolverSlot：MVP 仅输出焊接可达性结论，后续可直接挂载焊轨求解器。
================================================================================
"""
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple


class HardwareAssemblyProfile(ABC):
    """硬件装配抽象接口：封装移动平台、机械臂运动学、末端工具与传感器外参。"""

    @property
    @abstractmethod
    def profile_id(self) -> str:
        """返回当前硬件配置档案唯一标识。"""

    @abstractmethod
    def whole_body_mass_kg(self) -> float:
        """返回实机口径整机总质量（kg）。"""

    @abstractmethod
    def arm_nominal_reach_m(self) -> float:
        """返回机械臂名义臂展（m）。"""


class WorkpieceSceneProvider(ABC):
    """工件与场景数据源抽象接口（当前实现 RealSeamsJsonProvider，预留 STEP 导入器）。"""

    @abstractmethod
    def list_workpiece_ids(self) -> List[str]:
        """返回当前场景中全部可用工件 ID 列表。"""

    @abstractmethod
    def load_workpiece_data(self, workpiece_id: str) -> Dict[str, Any]:
        """加载指定工件的网格路径、焊缝折线、法向及局部包围盒元数据。"""


class ProcessRuleResolver(ABC):
    """焊接与扫描工艺规则解析抽象接口（按 seam_id 返回生效参数与工艺顺序）。"""

    @abstractmethod
    def resolve_for_seam(self, seam_id: str) -> Dict[str, Any]:
        """返回指定焊缝的生效工艺参数字典。"""

    @abstractmethod
    def resolve_order_rank(self, seam_ids: List[str]) -> Dict[str, Tuple[int, int]]:
        """返回各焊缝 (weld_order_1based, priority) 排序映射。"""


class WeldTrajectorySolverSlot(ABC):
    """实机焊接轨迹求解预留插槽。

    业务边界：
      - MVP v0.1 仅实现 evaluate_weld_reachability()，输出焊接可达性结论与安全裕度，
        严禁对外导出实机焊接执行轨迹（具体施焊由焊控团队接管）；
      - 后续若需与焊控团队联合离线仿真，可在子类覆写 solve_weld_trajectory()。
    """

    @abstractmethod
    def evaluate_weld_reachability(self, *args, **kwargs) -> Dict[str, Any]:
        """判定某站位对给定焊段的焊接可达性并返回安全裕度摘要。"""

    def solve_weld_trajectory(self, *args, **kwargs) -> Optional[Dict[str, Any]]:
        """预留接口：MVP 默认返回 None，不对外输出焊接执行轨迹。"""
        return None
