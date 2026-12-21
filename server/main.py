"""
================================================================================
文件：server/main.py
用途：FastAPI 无头规划后端应用工厂（挂载 CORS、PlanningJobManager 与全部 v1 路由）。
================================================================================
"""
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .job_manager import PlanningJobManager
from .routes_assets import router as assets_router
from .routes_plan import router as plan_router
from .routes_workspace import router as workspace_router


def create_app(app_root: Optional[str] = None, plan_cache_path: Optional[str] = None) -> FastAPI:
    """构建独立 FastAPI 实例（支持生产部署及 pytest TestClient 隔离测试）。"""
    app = FastAPI(
        title='移动焊接机器人离线全局规划与精配准扫描后端 API',
        version='0.1.0',
        description='Q2B 四激光版 + JAKA Zu7 + 35° 弯颈焊枪 + IL-PF170 离线规划与精配准扫描 C/S 无头服务（零 ROS 2 依赖，支持硬件/工件/环境 CAD 上传替换与 6-DoF 调位）',
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=['*'],
        allow_credentials=True,
        allow_methods=['*'],
        allow_headers=['*'],
    )
    app.state.job_manager = PlanningJobManager(app_root=app_root, plan_cache_path=plan_cache_path)
    app.include_router(assets_router)
    app.include_router(plan_router)
    app.include_router(workspace_router)
    return app


# 供 `uvicorn server.main:app` 直接导入使用的默认应用对象
app = create_app()
