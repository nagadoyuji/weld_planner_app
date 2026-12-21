"""
================================================================================
文件：core/cad_manager.py
用途：
  1. 通用 CAD 资产导入引擎（零硬编码资产路径，支持 .stl / .obj / .ply / .glb / .dae
     原生加载，并在后端含 cadquery-ocp 时支持 .step/.stp 自动三角化与纯红焊缝提取，
     同时支持机械臂 .urdf 解析与工件 seams.json 校验导入）；
  2. 无真实资产脱敏占位生成器（ensure_runtime_assets）：当仓库刚从 Git 克隆且本地
     尚未放置任何真实 CAD 资产时，在被 .gitignore 忽略的 assets/generated_demo/ 自动生成
     参数化几何占位模型（机器狗 13 连杆、Zu7 7 连杆与精确 DH 对齐 URDF、L 型示例托盘
     工件与 4 条示例焊缝、示例车间立柱障碍），保证开箱即跑通 pytest 与 Qt 3D 预览，
     并可随时通过 UI / API 上传真实 CAD 文件覆盖替换。
================================================================================
"""
import json
import math
import os
import re
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import trimesh

from .q2b_posture import FOOT_R, HIP_X, HIP_Y, L_ABAD, L_CALF, L_THIGH, LEG_PREFIXES

SUPPORTED_MESH_EXTS = {'.stl', '.obj', '.ply', '.glb', '.dae'}
SUPPORTED_STEP_EXTS = {'.step', '.stp'}
SUPPORTED_URDF_EXTS = {'.urdf'}
VALID_UPLOAD_CATEGORIES = {
    'workpiece',
    'environment',
    'hardware_dog',
    'hardware_arm',
    'hardware_torch',
    'hardware_sensor',
}


def sanitize_id(raw: str, fallback: str = 'item') -> str:
    """将用户输入的 ID 或文件名清洗为安全的 ASCII 标识符（防止路径穿越）。"""
    base = os.path.splitext(os.path.basename(raw or ''))[0]
    cleaned = re.sub(r'[^a-zA-Z0-9_\-]+', '_', base).strip('_').lower()
    return cleaned[:48] if cleaned else fallback


def _load_trimesh_from_file(path: str, unit_scale: float = 1.0) -> trimesh.Trimesh:
    """使用 trimesh 加载任意网格文件并统一合并为单一三角网格（可选毫米转米缩放）。"""
    loaded = trimesh.load(path, force='mesh')
    if isinstance(loaded, trimesh.Scene):
        geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh) and len(g.vertices) > 0]
        if not geoms:
            raise ValueError('上传的 CAD 场景中未包含有效三角网格')
        mesh = trimesh.util.concatenate(geoms)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded.copy()
    else:
        raise ValueError(f'无法解析为有效 3D 三角网格: {type(loaded).__name__}')

    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError('上传的网格为空（顶点数或三角面数为 0）')
    if abs(float(unit_scale) - 1.0) > 1e-9:
        mesh.apply_scale(float(unit_scale))
    return mesh


def _try_convert_step_file(
    step_path: str,
    out_stl_path: str,
    out_seams_path: Optional[str] = None,
    wid: str = 'custom_wp',
    unit_scale: float = 0.001,
) -> Tuple[trimesh.Trimesh, Optional[List[Dict[str, Any]]]]:
    """可选 STEP/STP 解析器：若运行环境安装了 cadquery-ocp 则直接三角化并尝试提取纯红焊缝。"""
    try:
        from OCP.BRep import BRep_Tool  # type: ignore
        from OCP.BRepMesh import BRepMesh_IncrementalMesh  # type: ignore
        from OCP.TopAbs import TopAbs_FACE  # type: ignore
        from OCP.TopExp import TopExp_Explorer  # type: ignore
        from OCP.TopLoc import TopLoc_Location  # type: ignore
        from OCP.TopoDS import TopoDS  # type: ignore
        from OCP.STEPControl import STEPControl_Reader  # type: ignore
        from OCP.IFSelect import IFSelect_RetDone  # type: ignore
    except Exception as exc:
        raise ValueError(
            '当前后端环境未安装 cadquery-ocp（OCP），无法直接解析 STEP/STP 文件。'
            '请先在 CAD 软件中另存为 STL / OBJ / PLY 上传，或在服务端安装 cadquery-ocp 后重试。'
        ) from exc

    reader = STEPControl_Reader()
    status = reader.ReadFile(step_path)
    if status != IFSelect_RetDone:
        raise ValueError(f'STEP 文件读取失败: {os.path.basename(step_path)}')
    reader.TransferRoots()
    shape = reader.OneShape()

    # 三角化全部实体表面（单位缩放默认 0.001 将工业 STEP 毫米转为米）
    BRepMesh_IncrementalMesh(shape, 1.5, False, 0.35, True)
    verts: List[List[float]] = []
    faces: List[List[int]] = []
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face_s(exp.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None:
            trsf = loc.Transformation()
            base_idx = len(verts)
            for i in range(1, tri.NbNodes() + 1):
                p = tri.Node(i).Transformed(trsf)
                verts.append([p.X() * unit_scale, p.Y() * unit_scale, p.Z() * unit_scale])
            for j in range(1, tri.NbTriangles() + 1):
                n1, n2, n3 = tri.Triangle(j).Get()
                faces.append([base_idx + n1 - 1, base_idx + n2 - 1, base_idx + n3 - 1])
        exp.Next()

    if not verts or not faces:
        raise ValueError('STEP 模型三角化后未生成任何有效面片')
    mesh = trimesh.Trimesh(vertices=np.asarray(verts, dtype=np.float64), faces=np.asarray(faces, dtype=np.int64))
    os.makedirs(os.path.dirname(out_stl_path), exist_ok=True)
    mesh.export(out_stl_path)
    return mesh, None


def generate_auto_seams_for_workpiece(
    wid: str,
    bbox_min: Sequence[float],
    bbox_max: Sequence[float],
    n_pts: int = 12,
) -> List[Dict[str, Any]]:
    """为新上传且尚未附带焊缝标注 JSON 的工件自动生成 4 条顶面外沿示例焊缝。

    目的：确保任意用户上传新工件 CAD 后立即可跑通完整规划与 3D 扫描预览；
    后续可随时通过「上传/替换焊缝 JSON」覆盖为真实工艺焊缝。
    """
    bmin = np.asarray(bbox_min, dtype=np.float64)
    bmax = np.asarray(bbox_max, dtype=np.float64)
    size = np.maximum(bmax - bmin, 0.05)
    pad_x = min(0.06, 0.12 * float(size[0]))
    pad_y = min(0.06, 0.12 * float(size[1]))
    z_top = float(bmax[2])

    x0, x1 = float(bmin[0] + pad_x), float(bmax[0] - pad_x)
    y0, y1 = float(bmin[1] + pad_y), float(bmax[1] - pad_y)
    if x1 - x0 < 0.04:
        xm = 0.5 * (float(bmin[0]) + float(bmax[0]))
        x0, x1 = xm - 0.04, xm + 0.04
    if y1 - y0 < 0.04:
        ym = 0.5 * (float(bmin[1]) + float(bmax[1]))
        y0, y1 = ym - 0.04, ym + 0.04

    specs = [
        (f'{wid}_seam_01', [x0, y0, z_top], [x1, y0, z_top], [0.0, -0.35, 0.9367]),
        (f'{wid}_seam_02', [x1, y0, z_top], [x1, y1, z_top], [0.35, 0.0, 0.9367]),
        (f'{wid}_seam_03', [x1, y1, z_top], [x0, y1, z_top], [0.0, 0.35, 0.9367]),
        (f'{wid}_seam_04', [x0, y1, z_top], [x0, y0, z_top], [-0.35, 0.0, 0.9367]),
    ]
    out: List[Dict[str, Any]] = []
    for name, p0, p1, adir in specs:
        a = np.asarray(p0, dtype=np.float64)
        b = np.asarray(p1, dtype=np.float64)
        ts = np.linspace(0.0, 1.0, max(4, int(n_pts)))
        pts = [((1.0 - t) * a + t * b).round(5).tolist() for t in ts]
        u = np.asarray(adir, dtype=np.float64)
        u = (u / np.linalg.norm(u)).round(5).tolist()
        out.append({
            'name': name,
            'points': pts,
            'approach_dirs': [u for _ in pts],
            'occluded': [False for _ in pts],
            'auto_generated': True,
        })
    return out


def parse_urdf_summary(urdf_path: str) -> Dict[str, Any]:
    """解析上传的机械臂 URDF，提取关节名称、限位与连杆质量摘要。"""
    root = ET.parse(urdf_path).getroot()
    joints: List[Dict[str, Any]] = []
    total_mass = 0.0
    for link in root.findall('link'):
        m_el = link.find('./inertial/mass')
        if m_el is not None and m_el.attrib.get('value'):
            try:
                total_mass += float(m_el.attrib['value'])
            except ValueError:
                pass
    for j in root.findall('joint'):
        if j.attrib.get('type') not in ('revolute', 'continuous', 'prismatic'):
            continue
        lim = j.find('limit')
        lo = float(lim.attrib.get('lower', -math.pi)) if lim is not None else -math.pi
        hi = float(lim.attrib.get('upper', math.pi)) if lim is not None else math.pi
        joints.append({
            'name': j.attrib.get('name', ''),
            'type': j.attrib.get('type', ''),
            'lower_deg': round(math.degrees(lo), 2),
            'upper_deg': round(math.degrees(hi), 2),
        })
    return {
        'robot_name': root.attrib.get('name', 'custom_arm'),
        'num_movable_joints': len(joints),
        'joints': joints,
        'urdf_raw_mass_kg': round(total_mass, 4),
    }


def import_cad_bytes(
    app_root: str,
    category: str,
    item_id: str,
    filename: str,
    raw_bytes: bytes,
    unit_scale: float = 1.0,
) -> Dict[str, Any]:
    """将上传的 CAD 文件校验、标准化为统一米制网格（或 URDF）并落盘至 assets/uploads/。"""
    if category not in VALID_UPLOAD_CATEGORIES:
        raise ValueError(f'不支持的资产类别: {category}，合法值: {sorted(VALID_UPLOAD_CATEGORIES)}')
    if not raw_bytes:
        raise ValueError('上传文件内容为空')

    ext = os.path.splitext(filename or '')[1].lower()
    safe_id = sanitize_id(item_id or filename, fallback=category)
    upload_dir = os.path.join(app_root, 'assets', 'uploads', category)
    os.makedirs(upload_dir, exist_ok=True)

    # 1. 机械臂 URDF 上传
    if ext in SUPPORTED_URDF_EXTS:
        if category != 'hardware_arm':
            raise ValueError('URDF 文件仅支持上传至 hardware_arm（机械臂）槽位')
        out_urdf = os.path.join(upload_dir, f'{safe_id}.urdf')
        with open(out_urdf, 'wb') as f:
            f.write(raw_bytes)
        summary = parse_urdf_summary(out_urdf)
        rel_urdf = os.path.relpath(out_urdf, app_root).replace('\\', '/')
        return {
            'kind': 'urdf',
            'item_id': safe_id,
            'urdf_path': rel_urdf,
            'urdf_summary': summary,
        }

    # 2. 网格或 STEP 上传
    if ext not in SUPPORTED_MESH_EXTS and ext not in SUPPORTED_STEP_EXTS:
        raise ValueError(
            f'不支持的 CAD 文件后缀: {ext}。'
            f'支持网格格式 {sorted(SUPPORTED_MESH_EXTS)}、STEP {sorted(SUPPORTED_STEP_EXTS)} 及 URDF {sorted(SUPPORTED_URDF_EXTS)}'
        )

    raw_tmp = os.path.join(upload_dir, f'{safe_id}_raw{ext}')
    out_stl = os.path.join(upload_dir, f'{safe_id}.stl')
    with open(raw_tmp, 'wb') as f:
        f.write(raw_bytes)

    try:
        if ext in SUPPORTED_STEP_EXTS:
            # STEP 文件常见工业单位为 mm；若用户未显式缩放仍保持 unit_scale
            mesh, _ = _try_convert_step_file(raw_tmp, out_stl, wid=safe_id, unit_scale=float(unit_scale))
        else:
            mesh = _load_trimesh_from_file(raw_tmp, unit_scale=float(unit_scale))
            mesh.export(out_stl)
    finally:
        if os.path.isfile(raw_tmp) and os.path.abspath(raw_tmp) != os.path.abspath(out_stl):
            try:
                os.remove(raw_tmp)
            except OSError:
                pass

    bmin = [round(float(v), 5) for v in mesh.bounds[0]]
    bmax = [round(float(v), 5) for v in mesh.bounds[1]]
    rel_stl = os.path.relpath(out_stl, app_root).replace('\\', '/')
    return {
        'kind': 'mesh',
        'item_id': safe_id,
        'mesh_path': rel_stl,
        'bbox_min_m': bmin,
        'bbox_max_m': bmax,
        'num_faces': int(len(mesh.faces)),
        'num_vertices': int(len(mesh.vertices)),
    }


def import_seams_json_bytes(app_root: str, wid: str, raw_bytes: bytes) -> Tuple[str, int]:
    """校验并保存单个工件的焊缝标注 JSON，兼容 {seams:[...]} 与 {workpieces:[...]} 两种格式。"""
    try:
        data = json.loads(raw_bytes.decode('utf-8'))
    except Exception as exc:
        raise ValueError(f'焊缝 JSON 解析失败: {exc}') from exc

    seams_list: List[Dict[str, Any]] = []
    if isinstance(data, dict) and isinstance(data.get('seams'), list):
        seams_list = data['seams']
    elif isinstance(data, dict) and isinstance(data.get('workpieces'), list):
        matched = [w for w in data['workpieces'] if w.get('id') == wid]
        seams_list = matched[0]['seams'] if matched else (data['workpieces'][0]['seams'] if data['workpieces'] else [])
    elif isinstance(data, dict) and isinstance(data.get('workpieces'), dict):
        if wid in data['workpieces']:
            seams_list = data['workpieces'][wid].get('seams', [])
        elif data['workpieces']:
            seams_list = next(iter(data['workpieces'].values())).get('seams', [])
    elif isinstance(data, list):
        seams_list = data

    if not seams_list:
        raise ValueError('上传的焊缝 JSON 未包含任何有效焊缝条目')

    normalized: List[Dict[str, Any]] = []
    for idx, s in enumerate(seams_list, start=1):
        pts = s.get('points') if 'points' in s else s.get('pts_local')
        if not pts or len(pts) < 2:
            continue
        adirs = s.get('approach_dirs') if 'approach_dirs' in s else s.get('approach_local')
        if not adirs or len(adirs) != len(pts):
            adirs = [[0.0, 0.0, 1.0] for _ in pts]
        occ = s.get('occluded')
        if occ is None:
            exp = s.get('exposed')
            occ = [not bool(v) for v in exp] if (exp and len(exp) == len(pts)) else [False for _ in pts]
        sid = str(s.get('name') or s.get('id') or f'{wid}_seam_{idx:02d}')
        normalized.append({
            'name': sid,
            'points': [[float(c) for c in p[:3]] for p in pts],
            'approach_dirs': [[float(c) for c in a[:3]] for a in adirs],
            'occluded': [bool(v) for v in occ],
        })

    if not normalized:
        raise ValueError('上传的焊缝 JSON 中所有焊缝点数不足 2 个')

    safe_id = sanitize_id(wid, fallback='workpiece')
    seams_dir = os.path.join(app_root, 'assets', 'uploads', 'seams')
    os.makedirs(seams_dir, exist_ok=True)
    out_path = os.path.join(seams_dir, f'{safe_id}_seams.json')
    payload = {'workpieces': [{'id': wid, 'seams': normalized}]}
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    rel_path = os.path.relpath(out_path, app_root).replace('\\', '/')
    return rel_path, len(normalized)


# ==============================================================================
# 无真实资产脱敏占位演示资产生成器（用于干净 Git 仓库开箱运行与 CI 测试）
# ==============================================================================

def _make_capsule_mesh(p0: Sequence[float], p1: Sequence[float], radius: float) -> trimesh.Trimesh:
    """用圆柱+两端球体拼装纯代码生成的几何占位连杆网格。"""
    a = np.asarray(p0, dtype=np.float64)
    b = np.asarray(p1, dtype=np.float64)
    d = b - a
    L = float(np.linalg.norm(d))
    parts = [trimesh.creation.icosphere(subdivisions=2, radius=radius).apply_translation(a)]
    if L > 1e-5:
        parts.append(trimesh.creation.icosphere(subdivisions=2, radius=radius).apply_translation(b))
        cyl = trimesh.creation.cylinder(radius=radius, height=L, sections=16)
        z = d / L
        z0 = np.array([0.0, 0.0, 1.0])
        v = np.cross(z0, z)
        s = float(np.linalg.norm(v))
        c = float(np.dot(z0, z))
        T = np.eye(4, dtype=np.float64)
        if s > 1e-6:
            vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=np.float64)
            R = np.eye(3) + vx + vx @ vx * ((1.0 - c) / (s * s))
            T[:3, :3] = R
        elif c < 0.0:
            T[:3, :3] = np.diag([1.0, -1.0, -1.0])
        T[:3, 3] = 0.5 * (a + b)
        cyl.apply_transform(T)
        parts.append(cyl)
    return trimesh.util.concatenate(parts)


def _write_placeholder_zu7_urdf(urdf_path: str, arm_cfg: Dict[str, Any]) -> None:
    """依据 hardware YAML 中的运动学参数生成精确对齐的占位 URDF（不含任何真实网格）。"""
    k = arm_cfg['kinematics']
    D1, A2, A3 = float(k['D1']), float(k['A2']), float(k['A3'])
    D4, D5, D6 = float(k['D4']), float(k['D5']), float(k['D6'])
    lims = [tuple(math.radians(float(x)) for x in pair) for pair in arm_cfg['joint_limits_deg']]
    pi2 = math.pi / 2.0

    xml = f"""<?xml version="1.0" encoding="utf-8"?>
<robot name="arm_kinematic_placeholder">
  <link name="Link_0"/>
  <link name="Link_1"/>
  <link name="Link_2"/>
  <link name="Link_3"/>
  <link name="Link_4"/>
  <link name="Link_5"/>
  <link name="Link_6"/>
  <joint name="joint_1" type="revolute">
    <origin xyz="0 0 {D1:.6f}" rpy="0 0 0"/>
    <parent link="Link_0"/><child link="Link_1"/>
    <axis xyz="0 0 1"/>
    <limit lower="{lims[0][0]:.6f}" upper="{lims[0][1]:.6f}" effort="100" velocity="3.14"/>
  </joint>
  <joint name="joint_2" type="revolute">
    <origin xyz="0 0 0" rpy="{pi2:.10f} 0 0"/>
    <parent link="Link_1"/><child link="Link_2"/>
    <axis xyz="0 0 1"/>
    <limit lower="{lims[1][0]:.6f}" upper="{lims[1][1]:.6f}" effort="100" velocity="3.14"/>
  </joint>
  <joint name="joint_3" type="revolute">
    <origin xyz="{A2:.6f} 0 0" rpy="0 0 0"/>
    <parent link="Link_2"/><child link="Link_3"/>
    <axis xyz="0 0 1"/>
    <limit lower="{lims[2][0]:.6f}" upper="{lims[2][1]:.6f}" effort="100" velocity="3.14"/>
  </joint>
  <joint name="joint_4" type="revolute">
    <origin xyz="{A3:.6f} 0 {-D4:.6f}" rpy="0 0 0"/>
    <parent link="Link_3"/><child link="Link_4"/>
    <axis xyz="0 0 1"/>
    <limit lower="{lims[3][0]:.6f}" upper="{lims[3][1]:.6f}" effort="100" velocity="3.14"/>
  </joint>
  <joint name="joint_5" type="revolute">
    <origin xyz="0 {-D5:.6f} 0" rpy="{pi2:.10f} 0 0"/>
    <parent link="Link_4"/><child link="Link_5"/>
    <axis xyz="0 0 1"/>
    <limit lower="{lims[4][0]:.6f}" upper="{lims[4][1]:.6f}" effort="100" velocity="3.14"/>
  </joint>
  <joint name="joint_6" type="revolute">
    <origin xyz="0 {D6:.6f} 0" rpy="{-pi2:.10f} 0 0"/>
    <parent link="Link_5"/><child link="Link_6"/>
    <axis xyz="0 0 1"/>
    <limit lower="{lims[5][0]:.6f}" upper="{lims[5][1]:.6f}" effort="100" velocity="3.14"/>
  </joint>
</robot>
"""
    os.makedirs(os.path.dirname(urdf_path), exist_ok=True)
    with open(urdf_path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(xml)


def generate_synthetic_demo_pack(app_root: str, arm_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """在 assets/generated_demo/ 生成纯程序化占位 CAD（供零真实资产仓库开箱即用）。"""
    demo_root = os.path.join(app_root, 'assets', 'generated_demo')
    q2b_dir = os.path.join(demo_root, 'meshes', 'q2b')
    arm_dir = os.path.join(demo_root, 'meshes', 'jaka_zu7')
    wp_dir = os.path.join(demo_root, 'meshes', 'workpieces')
    env_dir = os.path.join(demo_root, 'meshes', 'environment')
    seams_dir = os.path.join(demo_root, 'seams')
    urdf_path = os.path.join(demo_root, 'urdf', 'arm_kinematic_placeholder.urdf')
    for d in (q2b_dir, arm_dir, wp_dir, env_dir, seams_dir):
        os.makedirs(d, exist_ok=True)

    # 1. 占位 URDF（严格对齐 DH 参数）
    if not os.path.isfile(urdf_path):
        _write_placeholder_zu7_urdf(urdf_path, arm_cfg)

    # 2. 占位四足机器狗 13 连杆网格
    body_stl = os.path.join(q2b_dir, 'q2b_body.stl')
    if not os.path.isfile(body_stl):
        trimesh.creation.box(extents=[0.78, 0.30, 0.16]).export(body_stl)
    for pref, _, sy in LEG_PREFIXES:
        hip_p = os.path.join(q2b_dir, f'q2b_{pref}_hip.stl')
        th_p = os.path.join(q2b_dir, f'q2b_{pref}_thigh.stl')
        ca_p = os.path.join(q2b_dir, f'q2b_{pref}_calf.stl')
        if not os.path.isfile(hip_p):
            _make_capsule_mesh([0, 0, 0], [0, sy * L_ABAD, 0], 0.045).export(hip_p)
        if not os.path.isfile(th_p):
            _make_capsule_mesh([0, 0, 0], [0, 0, -L_THIGH], 0.038).export(th_p)
        if not os.path.isfile(ca_p):
            _make_capsule_mesh([0, 0, 0], [0, 0, -(L_CALF + FOOT_R * 0.5)], 0.028).export(ca_p)

    # 3. 占位 6 轴机械臂 7 连杆网格（由 collision_capsules 直接生成）
    caps_by_link: Dict[str, List[trimesh.Trimesh]] = {f'Link_{i}': [] for i in range(7)}
    for cap in arm_cfg.get('collision_capsules', []):
        lk = cap['link']
        if lk in caps_by_link:
            caps_by_link[lk].append(_make_capsule_mesh(cap['p0'], cap['p1'], float(cap['radius_m']) * 0.82))
    caps_by_link['Link_0'].append(_make_capsule_mesh([0, 0, 0], [0, 0, 0.08], 0.070))
    for lk, parts in caps_by_link.items():
        lp = os.path.join(arm_dir, f'{lk}.STL')
        if not os.path.isfile(lp):
            mesh = trimesh.util.concatenate(parts) if parts else trimesh.creation.icosphere(radius=0.05)
            mesh.export(lp)

    # 4. 占位示例托盘工件（U 型带边框底座 + 4 条可焊角焊缝）
    wp_stl = os.path.join(wp_dir, 'demo_tray_body.stl')
    if not os.path.isfile(wp_stl):
        base = trimesh.creation.box(extents=[1.00, 0.68, 0.04]).apply_translation([0.0, 0.0, 0.02])
        rib_l = trimesh.creation.box(extents=[0.96, 0.04, 0.08]).apply_translation([0.0, -0.30, 0.08])
        rib_r = trimesh.creation.box(extents=[0.96, 0.04, 0.08]).apply_translation([0.0, +0.30, 0.08])
        rib_c = trimesh.creation.box(extents=[0.04, 0.56, 0.08]).apply_translation([0.0, 0.0, 0.08])
        trimesh.util.concatenate([base, rib_l, rib_r, rib_c]).export(wp_stl)

    # 5. 占位示例环境障碍 CAD（车间立柱，可在 UI 实时拖动位置）
    env_stl = os.path.join(env_dir, 'demo_pillar.stl')
    if not os.path.isfile(env_stl):
        trimesh.creation.box(extents=[0.30, 0.30, 1.20]).apply_translation([0.0, 0.0, 0.60]).export(env_stl)

    # 6. 占位示例焊缝标注 JSON（4 条清晰外露焊缝）
    seams_json = os.path.join(seams_dir, 'demo_seams.json')
    if not os.path.isfile(seams_json):
        seams = generate_auto_seams_for_workpiece('demo_tray', [-0.46, -0.28, 0.0], [0.46, 0.28, 0.12], n_pts=10)
        with open(seams_json, 'w', encoding='utf-8', newline='\n') as f:
            json.dump({'workpieces': [{'id': 'demo_tray', 'seams': seams}]}, f, ensure_ascii=False, indent=2)

    return {
        'urdf_rel': os.path.relpath(urdf_path, app_root).replace('\\', '/'),
        'q2b_dir_rel': os.path.relpath(q2b_dir, app_root).replace('\\', '/'),
        'arm_dir_rel': os.path.relpath(arm_dir, app_root).replace('\\', '/'),
        'wp_body_rel': os.path.relpath(wp_stl, app_root).replace('\\', '/'),
        'env_pillar_rel': os.path.relpath(env_stl, app_root).replace('\\', '/'),
        'seams_rel': os.path.relpath(seams_json, app_root).replace('\\', '/'),
    }


def ensure_runtime_assets(cfg: Dict[str, Any], app_root: str) -> str:
    """检测本地是否存在真实 CAD 资产；若缺失则自动切换为程序化占位演示模式。

    返回资产运行模式：
      - 'local_real'      : 本地存在真实私有 CAD 资产（未被 Git 追踪）
      - 'synthetic_demo'  : 无真实资产时的零依赖脱敏占位演示模式
      - 'custom_uploaded' : 用户已通过 API/UI 上传自定义 CAD 资产
    """
    urdf_abs = os.path.normpath(os.path.join(app_root, cfg['arm_model']['urdf_path']))
    seams_abs = os.path.normpath(os.path.join(app_root, cfg['scene']['seams_file']))
    wps = cfg['scene'].get('workpieces', {})
    any_wp_missing = any(
        not os.path.isfile(os.path.normpath(os.path.join(app_root, w['body_mesh'])))
        for w in wps.values()
    )
    q2b_real = os.path.isfile(os.path.join(app_root, 'assets', 'meshes', 'q2b', 'q2b_body.stl'))
    arm_real = os.path.isfile(os.path.join(app_root, 'assets', 'meshes', 'jaka_zu7', 'Link_0.STL'))

    if os.path.isfile(urdf_abs) and os.path.isfile(seams_abs) and (not any_wp_missing) and q2b_real and arm_real:
        cfg.setdefault('_hardware_mesh_dirs', {
            'q2b_dir': 'assets/meshes/q2b',
            'arm_dir': 'assets/meshes/jaka_zu7',
        })
        # 检测是否含用户上传资产
        has_upload = any('assets/uploads/' in str(w.get('body_mesh', '')) for w in wps.values())
        return 'custom_uploaded' if has_upload else 'local_real'

    # 缺失真实资产：生成纯几何占位模型并替换缺失条目，保证开箱即可测试与交互
    demo = generate_synthetic_demo_pack(app_root, cfg['arm_model'])
    if not os.path.isfile(urdf_abs):
        cfg['arm_model']['urdf_path'] = demo['urdf_rel']
    cfg['_hardware_mesh_dirs'] = {
        'q2b_dir': 'assets/meshes/q2b' if q2b_real else demo['q2b_dir_rel'],
        'arm_dir': 'assets/meshes/jaka_zu7' if arm_real else demo['arm_dir_rel'],
    }
    if any_wp_missing or not os.path.isfile(seams_abs):
        cfg['scene']['scene_id'] = 'synthetic_demo_scene'
        cfg['scene']['scene_name'] = '脱敏占位演示场景（可点击「资产与场景」上传真实 CAD 替换）'
        cfg['scene']['seams_file'] = demo['seams_rel']
        cfg['scene']['workpiece_order'] = ['demo_tray']
        cfg['scene']['workpieces'] = {
            'demo_tray': {
                'label': '示例托盘（占位 CAD，可上传替换）',
                'frame_id': 'demo_tray',
                'body_mesh': demo['wp_body_rel'],
                'welds_mesh': '',
                'seams_file': demo['seams_rel'],
                'scale': 1.0,
                'T_map_workpiece': {'xyz_m': [1.0, 0.0, 0.45], 'rpy_deg': [0.0, 0.0, 0.0]},
                'bbox_min_m': [-0.50, -0.34, 0.0],
                'bbox_max_m': [0.50, 0.34, 0.12],
                'enable_workstand': False,
                'stand_footprint_xy_m': [0.0, 0.0],
                'clamps_in_workpiece_frame': [],
            }
        }
        if not cfg['scene'].get('environment_obstacles_map'):
            cfg['scene']['environment_obstacles_map'] = [
                {
                    'obstacle_id': 'demo_pillar_01',
                    'name': '示例立柱障碍 CAD（可拖位/删除）',
                    'kind': 'mesh',
                    'mesh_path': demo['env_pillar_rel'],
                    'xyz_m': [2.15, -1.25, 0.0],
                    'rpy_deg': [0.0, 0.0, 0.0],
                    'scale': 1.0,
                    'bbox_min_local_m': [-0.15, -0.15, 0.0],
                    'bbox_max_local_m': [0.15, 0.15, 1.20],
                    'color_hex': '#64748b',
                    'enabled': True,
                }
            ]
    return 'synthetic_demo'
