"""
================================================================================
文件：core/handoff_export.py
用途：生成面向在线导航、点云配准与臂控团队的【精简且带详尽中文参数注释】交付 JSON。
设计原则：
  1. 严格精简：剔除所有 3D UI 渲染冗余字段（如 point_state_codes、pts_map_m、
     q_deg、quat_xyzw、mesh_path 等），只保留在线执行必须的三阶段数据；
  2. 三阶段结构一目了然：
     - stage1_dog_navigation：机器狗到站位姿（工件系）、站姿与 2D 避障路径；
     - stage2_capture_registration：每站 n 个高覆盖/高特征点云采集位姿与机械臂过渡轨迹；
     - stage3_welding_tasks：按工艺顺序排列的机械臂焊接位姿与关节轨迹（趋近/施焊/撤回）；
  3. 顶层附带 `_field_comments` 字典，在保持 100% 标准合法 JSON 的前提下给出逐字段参数注释。
================================================================================
"""
import math
from typing import Any, Dict, List, Optional

from shared.mission_models import MissionPlan, Pose6D


def _pose6d_to_xyz_rpy(p: Pose6D) -> List[float]:
    """将 Pose6D 精简压缩为 [x, y, z, rx, ry, rz] (m, rad)。"""
    return [
        round(float(p.xyz_m[0]), 6),
        round(float(p.xyz_m[1]), 6),
        round(float(p.xyz_m[2]), 6),
        round(float(p.rpy_rad[0]), 6),
        round(float(p.rpy_rad[1]), 6),
        round(float(p.rpy_rad[2]), 6),
    ]


def build_team_handoff_json(
    plan: MissionPlan,
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """将内部完整 MissionPlan 精简转换为面向在线团队的标准化带注释三阶段任务包 JSON。"""
    hw = plan.metadata.hardware
    pp = plan.metadata.planning_params

    # 硬件外参摘要（用于在线端快速核对坐标系与安装偏置）
    home_q_deg = [float(v) for v in hw.get('home_q_deg', [90.0, 122.0, -126.0, 94.0, 90.0, 0.0])]
    home_q_rad = [round(math.radians(v), 6) for v in home_q_deg]

    tcp_mm_rad = hw.get('jaka_tool_tcp_mm_rad', [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    tcp_xyz_rpy = [
        round(float(tcp_mm_rad[0]) * 1e-3, 6),
        round(float(tcp_mm_rad[1]) * 1e-3, 6),
        round(float(tcp_mm_rad[2]) * 1e-3, 6),
        round(float(tcp_mm_rad[3]), 6),
        round(float(tcp_mm_rad[4]), 6),
        round(float(tcp_mm_rad[5]), 6),
    ]

    cam_in_flange = hw.get('camera_in_flange_xyz_rpy')
    if not cam_in_flange and cfg is not None:
        from .kinematics_zu7 import Zu7Kinematics
        from .torch_sensor import BentTorchSensorModel
        from .transforms import rot_to_rpy
        kin = Zu7Kinematics.from_config(cfg)
        tg = BentTorchSensorModel(cfg, kin)
        crpy = rot_to_rpy(tg.T_6_sensor[:3, :3])
        cam_in_flange = [
            round(float(tg.T_6_sensor[0, 3]), 6),
            round(float(tg.T_6_sensor[1, 3]), 6),
            round(float(tg.T_6_sensor[2, 3]), 6),
            round(float(crpy[0]), 6),
            round(float(crpy[1]), 6),
            round(float(crpy[2]), 6),
        ]
    cam_in_flange = cam_in_flange or [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    fov_hv = list(pp.get('capture_fov_hv_deg', [62.0, 46.0]))
    cam_range = list(pp.get('capture_range_m', [0.22, 0.80]))

    workpieces_out: Dict[str, Any] = {}
    for wid, wp in plan.workpieces.items():
        rpy_r = [round(math.radians(float(v)), 6) for v in wp.T_map_workpiece.rpy_deg]
        workpieces_out[wid] = {
            'workpiece_frame': wp.workpiece_frame,
            'T_map_workpiece_xyz_rpy': [
                round(float(wp.T_map_workpiece.xyz_m[0]), 5),
                round(float(wp.T_map_workpiece.xyz_m[1]), 5),
                round(float(wp.T_map_workpiece.xyz_m[2]), 5),
                rpy_r[0],
                rpy_r[1],
                rpy_r[2],
            ],
        }

    stations_out: List[Dict[str, Any]] = []
    for st in plan.weld_stations:
        bp = st.body_pose_detail
        stage1 = {
            'dog_pose_wp_xyyaw': [round(float(v), 5) for v in st.dog_pose_wp_xyyaw],
            'stance': st.stance.value,
            'body_z_pitch_roll': [
                round(float(bp.z_m), 4),
                round(float(bp.pitch_rad), 5),
                round(float(bp.roll_rad), 5),
            ],
            'transit_path_wp_xy': [
                [round(float(p[0]), 4), round(float(p[1]), 4)]
                for p in st.transit_from_prev_wp_xy
            ],
        }

        if st.capture_plan is not None:
            cp = st.capture_plan
            stage2 = {
                'requested_n': int(cp.requested_n),
                'planned_n': int(cp.planned_n),
                'cumulative_coverage_pct': round(float(cp.cumulative_coverage_pct), 1),
                'viewpoints': [
                    {
                        'view_id': vp.view_id,
                        'order': int(vp.order),
                        'camera_pose_wp_xyz_rpy': _pose6d_to_xyz_rpy(vp.camera_pose_wp),
                        'tcp_pose_wp_xyz_rpy': _pose6d_to_xyz_rpy(vp.tcp_pose_wp),
                        'arm_q_rad': [round(float(v), 6) for v in vp.q_rad],
                        'coverage_pct': round(float(vp.single_coverage_pct), 1),
                        'feature_score': round(float(vp.feature_score), 3),
                    }
                    for vp in cp.viewpoints
                ],
                'transition_trajectory_q_rad': [
                    [round(float(v), 6) for v in q]
                    for q in cp.transition_trajectory_q_rad
                ],
            }
        else:
            stage2 = {
                'requested_n': int(pp.get('capture_num_viewpoints', 4)),
                'planned_n': 0,
                'cumulative_coverage_pct': 0.0,
                'viewpoints': [],
                'transition_trajectory_q_rad': [],
            }

        def _pack_transit(tr_obj: Any) -> Optional[Dict[str, Any]]:
            if tr_obj is None:
                return None
            return {
                'from': tr_obj.from_label,
                'to': tr_obj.to_label,
                'via_mode': tr_obj.via_mode,
                'num_waypoints': int(tr_obj.num_waypoints),
                'waypoints_q_rad': [[round(float(v), 6) for v in q] for q in tr_obj.waypoints_q_rad],
                'waypoints_tcp_wp_xyz_rpy': [[round(float(v), 5) for v in p] for p in tr_obj.waypoints_tcp_pose_wp],
                'min_fcl_clearance_mm': round(float(tr_obj.min_fcl_clearance_mm), 3),
                'min_tip_angle_deg': round(float(tr_obj.min_tip_angle_deg), 2),
            }

        stage3: List[Dict[str, Any]] = []
        for wt in st.weld_tasks:
            stage3.append({
                'task_id': wt.task_id,
                'exec_order': int(wt.exec_order),
                'weld_order': int(wt.weld_order),
                'seam_id': wt.seam_id,
                'is_segmented': bool(wt.is_segmented),
                'segment_index': int(wt.segment_index),
                'process': {
                    'wire_stickout_m': round(float(wt.wire_stickout_m), 4),
                    'work_angle_deg': round(float(wt.work_angle_deg), 2),
                    'travel_angle_deg': round(float(wt.travel_angle_deg), 2),
                    'roll_deg': round(float(wt.roll_deg), 2),
                    'step_arc_m': round(float(wt.weld_trajectory.step_arc_m), 4),
                },
                'transit_from_prev': _pack_transit(wt.transit_from_prev),
                'approach_pose': {
                    'tcp_pose_wp_xyz_rpy': _pose6d_to_xyz_rpy(wt.approach_pose.tcp_pose_wp),
                    'arm_q_rad': [round(float(v), 6) for v in wt.approach_pose.q_rad],
                },
                'weld_trajectory': {
                    'num_waypoints': int(wt.weld_trajectory.num_waypoints),
                    'waypoints': [
                        {
                            's_m': round(float(wp_pt.s_m), 4),
                            'tcp_pose_wp_xyz_rpy': _pose6d_to_xyz_rpy(wp_pt.tcp_pose_wp),
                            'arm_q_rad': [round(float(v), 6) for v in wp_pt.q_rad],
                        }
                        for wp_pt in wt.weld_trajectory.waypoints
                    ],
                },
                'retract_pose': {
                    'tcp_pose_wp_xyz_rpy': _pose6d_to_xyz_rpy(wt.retract_pose.tcp_pose_wp),
                    'arm_q_rad': [round(float(v), 6) for v in wt.retract_pose.q_rad],
                },
            })

        stations_out.append({
            'station_id': st.station_id,
            'exec_order': int(st.exec_order),
            'workpiece_id': st.workpiece_id,
            'workpiece_frame': st.workpiece_frame,
            'stage1_dog_navigation': stage1,
            'stage2_capture_registration': stage2,
            'stage3_welding_tasks': stage3,
            'stage3_return_home': _pack_transit(st.return_home_transit),
        })

    return {
        '_field_comments': {
            '总览': '三阶段移动焊接在线任务包（精简交付版）：阶段一机器狗到站导航 -> 阶段二每站 n 个高覆盖/高特征点云采集配准 -> 阶段三机械臂连续焊接轨迹。全部作业点位均以各自工件坐标系 workpiece_frame 为主基准，单位统一为 m / rad。',
            '位姿与关节角约定': 'xyz_rpy = [x, y, z, rx, ry, rz] (m, rad)，姿态为固定轴（外旋）XYZ 欧拉角 R = Rz(rz)*Ry(ry)*Rx(rx)；xyyaw = [x, y, yaw] (m, rad)；arm_q_rad = [j1, j2, j3, j4, j5, j6] (rad，JAKA Zu7 1~6 轴顺序)。',
            'robot_config.dog_to_arm_xyz_m': '机械臂基座原点相对机器狗机身中心的安装偏置 [x, y, z] (m)，当前为狗背正中央 [0.0, 0.0, 0.0814]。',
            'robot_config.home_q_rad': '机器狗行进/换姿期间机械臂安全折叠收臂关节角 [j1..j6] (rad)。',
            'robot_config.tool_tcp_in_flange_xyz_rpy': '焊丝尖端 TCP 相对机械臂 Link_6 法兰坐标系的外参 [x, y, z, rx, ry, rz] (m, rad)。',
            'robot_config.camera_in_flange_xyz_rpy': '点云/线激光相机光心（发射窗）相对 Link_6 法兰坐标系的外参 [x, y, z, rx, ry, rz] (m, rad)，光轴沿局部 +Z。',
            'robot_config.camera_fov_hv_deg': '相机水平与垂直视场全角 [fov_h_deg, fov_v_deg] (度)。',
            'robot_config.camera_range_m': '相机有效点云采集工作距离范围 [min_m, max_m] (m)。',
            'workpieces.<id>.T_map_workpiece_xyz_rpy': '离线规划使用的工件在 map 坐标系下的参考摆放位姿 [x, y, z, rx, ry, rz] (m, rad)；在线执行时以实测粗/精配准位姿替代。',
            'stations[].stage1_dog_navigation': '【阶段一：机器狗点位】dog_pose_wp_xyyaw 为工件系下停站位姿 [x, y, yaw]；stance 为站姿档位（stand/lean_fwd/crouch/crouch_lean/kneel）；body_z_pitch_roll 为机身质心参考高度与姿态 [z(m), pitch(rad), roll(rad)]；transit_path_wp_xy 为上一站至本站的 2D 避障路径点序列 [[x, y], ...]。',
            'stations[].stage2_capture_registration': '【阶段二：采集点位与轨迹】每站选取 n 个高工件覆盖率、高几何特征点云采集视点（viewpoints，含 camera_pose_wp_xyz_rpy 相机光心位姿、tcp_pose_wp_xyz_rpy 焊枪 TCP 位姿、arm_q_rad 机械臂关节角、单点覆盖率 coverage_pct 与几何特征显著度 feature_score），以及连接收臂位与各采集点的无碰/无自碰关节过渡轨迹 transition_trajectory_q_rad。',
            'stations[].stage3_welding_tasks': '【阶段三：焊接与焊缝间空程轨迹】按工艺焊序 weld_order 排列的焊接任务列表；每条任务含工艺参数 process、前序姿态（末采集点 CAPn 或上一焊缝撤回位）至本焊缝趋近位的无碰撞/防失稳空程过渡轨迹 transit_from_prev（含 waypoints_q_rad 关节路点与 waypoints_tcp_wp_xyz_rpy 工件系 TCP 位姿，以及全程最小 FCL 间隙和最小抗倾覆稳定角）、焊前安全趋近位 approach_pose、等弧长连续焊接轨迹 weld_trajectory 与收弧安全撤回位 retract_pose。',
            'stations[].stage3_return_home': '【阶段三收尾：安全归位空程轨迹】本站最后一条焊缝收弧撤回后，机械臂在保持 0 碰撞与整机 3D 重心稳定前提下返回折叠收臂位 home_q 的连续关节与 TCP 轨迹。',
        },
        'schema_version': plan.schema_version,
        'plan_id': plan.metadata.plan_id,
        'generated_at': plan.metadata.generated_at,
        'robot_config': {
            'dog_model': hw.get('dog_model', ''),
            'arm_model': hw.get('arm_model', ''),
            'dog_to_arm_xyz_m': [round(float(v), 5) for v in hw.get('dog_to_arm_xyz_m', [0.0, 0.0, 0.0814])],
            'home_q_rad': home_q_rad,
            'tool_tcp_in_flange_xyz_rpy': tcp_xyz_rpy,
            'camera_in_flange_xyz_rpy': [round(float(v), 6) for v in cam_in_flange],
            'camera_fov_hv_deg': [round(float(fov_hv[0]), 2), round(float(fov_hv[1]), 2)],
            'camera_range_m': [round(float(cam_range[0]), 4), round(float(cam_range[1]), 4)],
        },
        'workpieces': workpieces_out,
        'stations': stations_out,
    }
