"""
visualize_realtime_voxel.py - 实时体素下采样聚类与目标追踪可视化脚本

核心功能：
- 体素下采样与半径去噪，近实时模拟聚类效果并保留intensity强度着色
- 结合现有IndoorTracker执行簇质心与置信度跟踪，渲染线框与编号

关键接口：
- visualize_loop(frame_files: list, fps: float, roi: dict, z_min: float, z_max: float, voxel_size: float, eps: float, min_points: int, save_room_box: bool, work_dir: str): 自动播放与清理
- voxel_downsample_with_intensity(points: np.ndarray, intensity: np.ndarray, voxel_size: float): 返回体素平均后的点与强度

参数规范：
- fps: 目标刷新频率，默认10Hz
- voxel_size: 体素尺寸，单位米，建议0.03~0.10
- eps/min_points: DBSCAN参数，默认0.4/10
- z_min/z_max: 直通滤波高度范围，单位米，默认0.3/2.2

修改记录：
v1.1 新增文件头说明、强度渐变色、房间线框滑窗估计、临时目录清理与进度输出
"""
import os
import glob
import time
import atexit
import argparse
import shutil
import numpy as np
import pandas as pd
import open3d as o3d
import matplotlib.pyplot as plt
from visualize_clusters2 import IndoorTracker, get_tracker_bbox_lineset, get_tracker_ids_mesh
from collections import deque
try:
    import hdbscan as CPUHDBSCAN
    _HAS_CPU_HDBSCAN = True
except Exception:
    _HAS_CPU_HDBSCAN = False

def list_frame_files(dirpath):
    pattern = os.path.join(dirpath, "* (Frame *).csv")
    files = glob.glob(pattern)
    if not files:
        files = glob.glob(os.path.join(dirpath, "*.csv"))
    files.sort()
    return files

def load_points_with_intensity(filename):
    try:
        df = pd.read_csv(filename, usecols=['Point_X', 'Point_Y', 'Point_Z', 'intensity'])
        pts = df[['Point_X', 'Point_Y', 'Point_Z']].to_numpy(dtype=np.float64)
        inten = df['intensity'].to_numpy(dtype=np.float64)
        return pts, inten, df
    except Exception:
        try:
            df = pd.read_csv(filename)
            pts = df[['Point_X', 'Point_Y', 'Point_Z']].to_numpy(dtype=np.float64)
            inten = df['intensity'].to_numpy(dtype=np.float64) if 'intensity' in df.columns else np.ones(len(pts), dtype=np.float64)
            return pts, inten, df
        except Exception:
            return np.empty((0,3), dtype=np.float64), np.empty((0,), dtype=np.float64), None

def filter_points_roi_df(df, roi):
    if df is None:
        return df
    if roi is None:
        return df
    mask = np.ones(len(df), dtype=bool)
    if 'x' in roi:
        mask &= (df['Point_X'] >= roi['x'][0]) & (df['Point_X'] <= roi['x'][1])
    if 'y' in roi:
        mask &= (df['Point_Y'] >= roi['y'][0]) & (df['Point_Y'] <= roi['y'][1])
    if 'z' in roi:
        mask &= (df['Point_Z'] >= roi['z'][0]) & (df['Point_Z'] <= roi['z'][1])
    return df[mask]

def pass_through_z_df(df, z_min, z_max):
    if df is None:
        return df
    return df[(df['Point_Z'] >= z_min) & (df['Point_Z'] <= z_max)]

def voxel_downsample_with_intensity(points, intensity, voxel_size):
    if voxel_size is None or voxel_size <= 0.0 or len(points) == 0:
        return points, intensity
    idx = np.floor(points / voxel_size).astype(np.int64)
    uniq, inv = np.unique(idx, axis=0, return_inverse=True)
    counts = np.bincount(inv)
    sx = np.bincount(inv, weights=points[:,0])
    sy = np.bincount(inv, weights=points[:,1])
    sz = np.bincount(inv, weights=points[:,2])
    si = np.bincount(inv, weights=intensity)
    px = sx / counts
    py = sy / counts
    pz = sz / counts
    pi = si / counts
    ds_points = np.stack([px, py, pz], axis=1)
    ds_intensity = pi
    return ds_points, ds_intensity

def denoise_radius(points, nb_points=10, radius=0.3):
    if len(points) == 0:
        return points
    p = o3d.geometry.PointCloud()
    p.points = o3d.utility.Vector3dVector(points)
    p, _ = p.remove_radius_outlier(nb_points=nb_points, radius=radius)
    return np.asarray(p.points)

def pca_align(points, target_normal=None):
    if len(points) == 0:
        return points
    pts = points - np.mean(points, axis=0)
    C = np.cov(pts.T)
    w, V = np.linalg.eigh(C)
    idx = np.argsort(w)[::-1]
    V = V[:, idx]
    R = np.eye(3)
    if target_normal is not None:
        n = np.asarray(target_normal, dtype=np.float64)
        n = n/np.linalg.norm(n)
        z = np.array([0.0,0.0,1.0], dtype=np.float64)
        axis = np.cross(n, z)
        s = np.linalg.norm(axis)
        c = np.dot(n, z)
        if s > 1e-8:
            ux, uy, uz = axis/s
            K = np.array([[0,-uz,uy],[uz,0,-ux],[-uy,ux,0]])
            R = np.eye(3) + K + K @ K * ((1 - c) / (s * s))
    M = V.T @ R
    aligned = pts @ M.T
    return aligned + np.mean(points, axis=0)
def cluster_dbscan(points, eps=0.4, min_points=10):
    if len(points) == 0:
        return np.empty((0,), dtype=np.int32)
    p = o3d.geometry.PointCloud()
    p.points = o3d.utility.Vector3dVector(points)
    labels = np.array(p.cluster_dbscan(eps=eps, min_points=min_points, print_progress=False))
    if labels.ndim == 0:
        labels = np.empty((0,), dtype=np.int32)
    return labels.astype(np.int32)

def cluster_hdbscan(points, min_points=10):
    if len(points) == 0:
        return np.empty((0,), dtype=np.int32)
    if _HAS_CPU_HDBSCAN:
        try:
            model = CPUHDBSCAN.HDBSCAN(min_cluster_size=max(5, int(min_points)), min_samples=max(5, int(min_points//2)))
            labels = model.fit_predict(points.astype(np.float64))
            return labels.astype(np.int32)
        except Exception:
            pass
    return cluster_dbscan(points, eps=0.4, min_points=min_points)

def intensity_to_colors(intensity, min_val=0.0, max_val=150.0):
    if len(intensity) == 0:
        return np.empty((0,3), dtype=np.float64)
    min_val = float(min_val)
    max_val = float(max_val)
    if max_val <= min_val:
        max_val = min_val + 1.0
    norm = np.clip((intensity - min_val) / (max_val - min_val), 0.0, 1.0)
    cmap = plt.get_cmap('viridis')
    cols = cmap(norm)[:, :3]
    return cols.astype(np.float64)

def compute_room_bounds_from_buffer(buf_points):
    if len(buf_points) == 0:
        return None
    pts = np.vstack(buf_points)
    if len(pts) == 0:
        return None
    x0, x1 = np.percentile(pts[:,0], 1), np.percentile(pts[:,0], 99)
    y0, y1 = np.percentile(pts[:,1], 1), np.percentile(pts[:,1], 99)
    z0, z1 = np.percentile(pts[:,2], 1), np.percentile(pts[:,2], 99)
    return {'x': (x0, x1), 'y': (y0, y1), 'z': (z0, z1)}

def build_room_box_lineset(bounds, color=(0.0, 1.0, 0.0)):
    if bounds is None:
        return None
    min_bound = np.array([bounds['x'][0], bounds['y'][0], bounds['z'][0]])
    max_bound = np.array([bounds['x'][1], bounds['y'][1], bounds['z'][1]])
    corners = np.array([
        [min_bound[0], min_bound[1], min_bound[2]],
        [max_bound[0], min_bound[1], min_bound[2]],
        [max_bound[0], max_bound[1], min_bound[2]],
        [min_bound[0], max_bound[1], min_bound[2]],
        [min_bound[0], min_bound[1], max_bound[2]],
        [max_bound[0], min_bound[1], max_bound[2]],
        [max_bound[0], max_bound[1], max_bound[2]],
        [min_bound[0], max_bound[1], max_bound[2]],
    ], dtype=np.float64)
    lines = np.array([[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]], dtype=np.int32)
    colors = np.tile(np.array(color, dtype=np.float64), (len(lines),1))
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(corners)
    ls.lines = o3d.utility.Vector2iVector(lines)
    ls.colors = o3d.utility.Vector3dVector(colors)
    return ls

def _detect_inverted_z(points):
    if len(points) == 0:
        return False
    z = points[:,2]
    if np.mean(z) < 0.0:
        return True
    neg_ratio = np.sum(z < 0.0) / float(len(z))
    return neg_ratio > 0.6

def _apply_statistical_filter(points, intensity, nb_neighbors=50, std_ratio=1.0):
    if len(points) == 0:
        return points, intensity
    p = o3d.geometry.PointCloud()
    p.points = o3d.utility.Vector3dVector(points)
    p, ind = p.remove_statistical_outlier(nb_neighbors=int(nb_neighbors), std_ratio=float(std_ratio))
    pts = np.asarray(p.points)
    if len(intensity) == len(points):
        mask = np.zeros(len(points), dtype=bool)
        mask[np.array(ind, dtype=np.int64)] = True
        inten = intensity[mask]
    else:
        inten = intensity[:len(pts)]
    return pts, inten

def _remove_walls_by_dbscan(points, intensity, eps=0.4, min_points=10, ratio_low=0.25, ratio_high=0.9, intensity_thresh=30.0):
    if len(points) == 0:
        return points, intensity
    labels = cluster_dbscan(points, eps=eps, min_points=min_points)
    if len(labels) == 0:
        return points, intensity
    keep_mask = np.ones(len(points), dtype=bool)
    total = float(len(points))
    uniq = np.unique(labels)
    for lbl in uniq:
        if lbl == -1:
            continue
        idx = np.where(labels == lbl)[0]
        if len(idx) == 0:
            continue
        ratio = len(idx) / total
        inten_mean = float(np.mean(intensity[idx])) if len(intensity) == len(points) else 1.0
        is_wall = (ratio >= ratio_low and ratio <= ratio_high) or (inten_mean < intensity_thresh)
        if is_wall:
            keep_mask[idx] = False
    pts = points[keep_mask]
    inten = intensity[keep_mask] if len(intensity) == len(points) else intensity[:len(pts)]
    return pts, inten

def _remove_horizontal_planes(points, z_ground_thresh=0.3, table_low=0.5, table_high=1.0, plane_dist_thresh=0.15, max_iters=5, min_area_floor=2.0, min_area_table=0.2, floor_angle_tol_deg=10.0):
    if len(points) == 0:
        return np.arange(len(points), dtype=np.int64)
    indices = np.arange(len(points), dtype=np.int64)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    iters = 0
    while iters < max_iters and len(pcd.points) >= 100:
        plane_model, inliers = pcd.segment_plane(distance_threshold=plane_dist_thresh, ransac_n=3, num_iterations=1000)
        if len(inliers) < 50:
            break
        a, b, c, d = plane_model
        n = np.array([a, b, c], dtype=np.float64)
        pts_in = np.asarray(pcd.points)[inliers]
        if len(pts_in) < 3:
            break
        area, ang_deg = _plane_area_and_angle(pts_in, n)
        is_horizontal = (ang_deg <= floor_angle_tol_deg) or (abs(180.0 - ang_deg) <= floor_angle_tol_deg)
        if not is_horizontal:
            break
        zc = float(np.mean(pts_in[:,2]))
        remove = False
        if zc <= z_ground_thresh and area >= min_area_floor:
            remove = True
        if (zc >= table_low and zc <= table_high) and (area >= min_area_table and area < min_area_floor * 0.8):
            remove = True
        if remove:
            mask = np.ones(len(indices), dtype=bool)
            mask[np.array(inliers, dtype=np.int64)] = False
            indices = indices[mask]
            pcd = pcd.select_by_index(inliers, invert=True)
            iters += 1
        else:
            break
    return indices

def get_behavior_bbox_lineset(tracks, behavior_tags):
    box_points = []
    box_lines = []
    colors = []
    pattern = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]]
    off = 0
    for tid, trk in tracks.items():
        if trk.get('hits', 0) < 5:
            continue
        if trk.get('missed', 0) > 0:
            continue
        cx, cy, cz = trk['pos']
        dx, dy, dz = trk['dims'] / 2.0
        corners = np.array([
            [cx - dx, cy - dy, cz - dz], [cx + dx, cy - dy, cz - dz],
            [cx + dx, cy + dy, cz - dz], [cx - dx, cy + dy, cz - dz],
            [cx - dx, cy - dy, cz + dz], [cx + dx, cy - dy, cz + dz],
            [cx + dx, cy + dy, cz + dz], [cx - dx, cy + dy, cz + dz],
        ])
        box_points.append(corners)
        for L in pattern:
            box_lines.append([L[0]+off, L[1]+off])
        tag = behavior_tags.get(tid)
        if tag == 'fall':
            c = [1.0, 0.0, 0.0]
        elif tag == 'loiter':
            c = [1.0, 1.0, 0.0]
        elif tag == 'chase':
            c = [0.0, 1.0, 0.0]
        elif tag == 'fight':
            c = [1.0, 0.0, 1.0]
        else:
            c = [1.0, 0.5, 0.0]
        for _ in range(12):
            colors.append(c)
        off += 8
    if not box_points:
        return None
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(np.vstack(box_points))
    ls.lines = o3d.utility.Vector2iVector(np.array(box_lines).astype(np.int32))
    ls.colors = o3d.utility.Vector3dVector(colors)
    return ls

def _update_behaviors(tracks, pos_hist, height_hist, fps=10.0):
    tags = {}
    for tid, trk in tracks.items():
        if trk.get('missed', 0) > 0:
            continue
        h = float(trk['dims'][2])
        p = np.array(trk['pos'][:2], dtype=np.float64)
        dq_h = height_hist.setdefault(tid, deque(maxlen=20))
        dq_p = pos_hist.setdefault(tid, deque(maxlen=20))
        dq_h.append(h)
        dq_p.append(p)
        fall = False
        if len(dq_h) >= 20:
            prev = np.mean(list(dq_h)[:10])
            curr = np.mean(list(dq_h)[-10:])
            if prev > 0.0 and curr < 0.5 * prev:
                fall = True
        loiter = False
        if len(dq_p) >= 50:
            d = np.linalg.norm(dq_p[-1] - dq_p[0])
            loiter = d <= 1.5 and trk.get('is_static', False)
        tags_tid = None
        if fall:
            tags_tid = 'fall'
        elif loiter:
            tags_tid = 'loiter'
        tags[tid] = tags_tid
    tids = list(tracks.keys())
    if len(tids) >= 2:
        ps = {tid: np.array(tracks[tid]['pos'][:2], dtype=np.float64) for tid in tids}
        vs = {tid: np.linalg.norm(tracks[tid].get('physical_velocity', np.zeros(3))[:2]) for tid in tids}
        for i in range(len(tids)):
            for j in range(i+1, len(tids)):
                ti, tj = tids[i], tids[j]
                vi, vj = vs[ti], vs[tj]
                if vi > 1.5 and vj > 1.5:
                    dqs_i = pos_hist.get(ti, deque(maxlen=3))
                    dqs_j = pos_hist.get(tj, deque(maxlen=3))
                    if len(dqs_i) >= 3 and len(dqs_j) >= 3:
                        di = [np.linalg.norm(dqs_i[k] - dqs_j[k]) for k in range(-3, 0)]
                        if len(di) == 3 and (di[2] < di[1] < di[0]) and (di[0] - di[2] > 0.3):
                            tags[ti] = tags.get(ti) or 'chase'
                            tags[tj] = tags.get(tj) or 'chase'
                if np.linalg.norm(ps[ti] - ps[tj]) <= 2.0:
                    sp_i = [np.linalg.norm(np.diff(np.array(pos_hist.get(ti, deque(maxlen=6))), axis=0), ord=1) if len(pos_hist.get(ti, deque(maxlen=6))) >= 2 else 0.0]
                    sp_j = [np.linalg.norm(np.diff(np.array(pos_hist.get(tj, deque(maxlen=6))), axis=0), ord=1) if len(pos_hist.get(tj, deque(maxlen=6))) >= 2 else 0.0]
                    if (len(sp_i) > 0 and len(sp_j) > 0) and (sp_i[0] + sp_j[0] > 1.5):
                        tags[ti] = tags.get(ti) or 'fight'
                        tags[tj] = tags.get(tj) or 'fight'
    return tags

def get_pred_bbox_lineset(tracks):
    box_points = []
    box_lines = []
    colors = []
    pattern = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]]
    off = 0
    for tid, trk in tracks.items():
        if trk.get('pred_pos') is None:
            continue
        if trk.get('missed', 0) > 0:
            continue
        cx, cy, cz = trk['pred_pos']
        dx, dy, dz = trk['dims'] / 2.0
        corners = np.array([
            [cx - dx, cy - dy, cz - dz], [cx + dx, cy - dy, cz - dz],
            [cx + dx, cy + dy, cz - dz], [cx - dx, cy + dy, cz - dz],
            [cx - dx, cy - dy, cz + dz], [cx + dx, cy - dy, cz + dz],
            [cx + dx, cy + dy, cz + dz], [cx - dx, cy + dy, cz + dz],
        ])
        box_points.append(corners)
        for L in pattern:
            box_lines.append([L[0]+off, L[1]+off])
        for _ in range(12):
            colors.append([0.0, 1.0, 1.0])
        off += 8
    if not box_points:
        return None
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(np.vstack(box_points))
    ls.lines = o3d.utility.Vector2iVector(np.array(box_lines).astype(np.int32))
    ls.colors = o3d.utility.Vector3dVector(colors)
    return ls

def _plane_area_and_angle(pts_in, n):
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    nn = n/np.linalg.norm(n)
    if np.allclose(np.abs(np.dot(nn, ref)), 1.0, atol=1e-3):
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u = np.cross(nn, ref)
    if np.linalg.norm(u) < 1e-8:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        u = np.cross(nn, ref)
    u = u/np.linalg.norm(u)
    v = np.cross(nn, u)
    v = v/np.linalg.norm(v)
    proj_u = pts_in @ u
    proj_v = pts_in @ v
    len_u = np.max(proj_u) - np.min(proj_u)
    len_v = np.max(proj_v) - np.min(proj_v)
    area = float(len_u * len_v)
    nz = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    cosang = np.clip(np.abs(np.dot(nn, nz)), 0.0, 1.0)
    ang_deg = np.degrees(np.arccos(cosang))
    return area, ang_deg

def remove_large_planes_indices(points, plane_dist_thresh=0.15, max_planes=5, min_ratio=0.05, min_area=5.0, wall_angle_tol_deg=15.0, floor_angle_tol_deg=10.0):
    if len(points) == 0 or max_planes <= 0:
        return np.arange(len(points), dtype=np.int64)
    indices = np.arange(len(points), dtype=np.int64)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    orig = len(points)
    for _ in range(max_planes):
        if len(pcd.points) < 100:
            break
        plane_model, inliers = pcd.segment_plane(distance_threshold=plane_dist_thresh, ransac_n=3, num_iterations=1000)
        if len(inliers) < orig * min_ratio:
            break
        a, b, c, d = plane_model
        n = np.array([a, b, c], dtype=np.float64)
        pts_in = np.asarray(pcd.points)[inliers]
        if len(pts_in) < 3:
            break
        area, ang_deg = _plane_area_and_angle(pts_in, n)
        is_vertical = abs(90.0 - ang_deg) <= wall_angle_tol_deg
        is_horizontal = (ang_deg <= floor_angle_tol_deg) or (abs(180.0 - ang_deg) <= floor_angle_tol_deg)
        if area >= min_area and (is_vertical or is_horizontal):
            mask = np.ones(len(indices), dtype=bool)
            mask[np.array(inliers, dtype=np.int64)] = False
            indices = indices[mask]
            pcd = pcd.select_by_index(inliers, invert=True)
        else:
            break
    return indices

def shrink_room_bounds(bounds, margin=0.5):
    if bounds is None:
        return None
    x0, x1 = bounds['x']
    y0, y1 = bounds['y']
    z0, z1 = bounds['z']
    return {'x': (x0 + margin, x1 - margin), 'y': (y0 + margin, y1 - margin), 'z': (z0, z1)}

class StaticFilter:
    def __init__(self, voxel_size=0.05, max_len=20, threshold=12):
        self.voxel_size = max(1e-6, float(voxel_size))
        self.counts = {}
        self.buf = deque()
        self.max_len = int(max_len)
        self.threshold = int(threshold)
    def _keys(self, points):
        if len(points) == 0:
            return []
        idx = np.floor(points / self.voxel_size).astype(np.int64)
        return [tuple(t) for t in idx]
    def mask(self, points):
        keys = self._keys(points)
        if not keys:
            return np.ones((0,), dtype=bool), keys
        m = np.array([self.counts.get(k, 0) < self.threshold for k in keys], dtype=bool)
        return m, keys
    def update(self, keys):
        s = set(keys)
        self.buf.append(s)
        for k in s:
            self.counts[k] = self.counts.get(k, 0) + 1
        if len(self.buf) > self.max_len:
            old = self.buf.popleft()
            for k in old:
                c = self.counts.get(k, 0)
                if c <= 1:
                    self.counts.pop(k, None)
                else:
                    self.counts[k] = c - 1

def visualize_loop(frame_files, fps, roi, z_min, z_max, voxel_size, eps, min_points, save_room_box, work_dir, pca_align_enable=False, max_planes=5, plane_dist_thresh=0.15, enable_behavior=True, enable_wall_removal=True, enable_ground_removal=True, enable_stat_filter=True):
    if not frame_files:
        return
    paused = False
    def _toggle_pause(v):
        nonlocal paused
        paused = not paused
        return False
    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(window_name="Realtime Voxel Clusters")
    vis.get_render_option().background_color = np.asarray([0, 0, 0])
    vis.get_render_option().point_size = 1.0
    vis.register_key_callback(32, _toggle_pause)
    start_idx = 0
    pcd = o3d.geometry.PointCloud()
    room_box = None
    bbox_lineset = None
    pred_lineset = None
    ids_geom = None
    tracker = IndoorTracker()
    buf_points = []
    max_buf_frames = 20
    roi_current = roi
    static_filter = StaticFilter(voxel_size=max(voxel_size, 0.05), max_len=20, threshold=12)
    z_inverted = False
    pos_hist = {}
    height_hist = {}
    p0, i0, df0 = load_points_with_intensity(frame_files[0])
    if df0 is not None:
        df0 = filter_points_roi_df(df0, roi_current)
        df0 = pass_through_z_df(df0, z_min, z_max)
        p0 = df0[['Point_X','Point_Y','Point_Z']].to_numpy(dtype=np.float64)
        i0 = df0['intensity'].to_numpy(dtype=np.float64) if 'intensity' in df0.columns else np.ones(len(p0), dtype=np.float64)
    if len(p0) > 0:
        z_inverted = _detect_inverted_z(p0)
        if z_inverted:
            p0[:,2] = -p0[:,2]
    if len(p0) > 0 and max_planes > 0 and enable_wall_removal:
        keep_idx0 = remove_large_planes_indices(p0, plane_dist_thresh=plane_dist_thresh, max_planes=max_planes)
        p0 = p0[keep_idx0]
        i0 = i0[keep_idx0] if len(i0) == len(keep_idx0) else i0[:len(p0)]
        m0, keys0 = static_filter.mask(p0)
        p0 = p0[m0]
        i0 = i0[m0] if len(i0) == len(m0) else i0[:len(p0)]
        static_filter.update(keys0)
    if enable_stat_filter:
        p0, i0 = _apply_statistical_filter(p0, i0, nb_neighbors=50, std_ratio=1.0)
    if len(p0) == 0:
        for j, f in enumerate(frame_files):
            pj, ij, dfj = load_points_with_intensity(f)
            if dfj is not None:
                dfj = filter_points_roi_df(dfj, roi_current)
                dfj = pass_through_z_df(dfj, z_min, z_max)
                pj = dfj[['Point_X','Point_Y','Point_Z']].to_numpy(dtype=np.float64)
                ij = dfj['intensity'].to_numpy(dtype=np.float64) if 'intensity' in dfj.columns else np.ones(len(pj), dtype=np.float64)
            if len(pj) > 0:
                start_idx = j
                p0, i0 = pj, ij
                break
        if len(p0) == 0:
            vis.destroy_window()
            return
    if len(p0) > 0:
        if z_inverted:
            p0[:,2] = -p0[:,2]
        if max_planes > 0 and enable_wall_removal:
            keep_idx0 = remove_large_planes_indices(p0, plane_dist_thresh=plane_dist_thresh, max_planes=max_planes)
            p0 = p0[keep_idx0]
            i0 = i0[keep_idx0] if len(i0) == len(keep_idx0) else i0[:len(p0)]
        m0, keys0 = static_filter.mask(p0)
        p0 = p0[m0]
        i0 = i0[m0] if len(i0) == len(m0) else i0[:len(p0)]
        static_filter.update(keys0)
        if enable_stat_filter:
            p0, i0 = _apply_statistical_filter(p0, i0, nb_neighbors=50, std_ratio=1.0)
        if enable_wall_removal:
            p0, i0 = _remove_walls_by_dbscan(p0, i0, eps=eps, min_points=min_points, ratio_low=0.25, ratio_high=0.9, intensity_thresh=30.0)
        if enable_ground_removal:
            idx_h = _remove_horizontal_planes(p0, z_ground_thresh=0.3, table_low=0.5, table_high=1.0, plane_dist_thresh=plane_dist_thresh)
            p0 = p0[idx_h]
            i0 = i0[idx_h] if len(i0) == len(idx_h) else i0[:len(p0)]
    p0, i0 = voxel_downsample_with_intensity(p0, i0, voxel_size)
    p0 = denoise_radius(p0, nb_points=10, radius=0.3)
    if len(p0) > 30000:
        ridx = np.random.choice(len(p0), 30000, replace=False)
        p0 = p0[ridx]
        i0 = i0[ridx] if len(i0) == len(ridx) else i0[:len(p0)]
    if len(p0) != len(i0):
        i0 = i0[:len(p0)] if len(i0) > len(p0) else np.pad(i0, (0, len(p0)-len(i0)), constant_values=1.0)
    cols0 = intensity_to_colors(i0)
    pcd.points = o3d.utility.Vector3dVector(p0)
    pcd.colors = o3d.utility.Vector3dVector(cols0)
    vis.add_geometry(pcd)
    room_bounds = None
    for idx, f in enumerate(frame_files[start_idx:], start=start_idx):
        if not vis.poll_events():
            break
        if paused:
            while paused:
                if not vis.poll_events():
                    vis.destroy_window()
                    return
                vis.update_renderer()
                time.sleep(0.01)
        t0 = time.time()
        pts, inten, df = load_points_with_intensity(f)
        if df is not None:
            df = filter_points_roi_df(df, roi_current)
            df = pass_through_z_df(df, z_min, z_max)
            pts = df[['Point_X','Point_Y','Point_Z']].to_numpy(dtype=np.float64)
            inten = df['intensity'].to_numpy(dtype=np.float64) if 'intensity' in df.columns else np.ones(len(pts), dtype=np.float64)
        if len(pts) > 0 and z_inverted:
            pts[:,2] = -pts[:,2]
        t1 = time.time()
        if len(pts) > 0 and max_planes > 0 and enable_wall_removal:
            keep_idx = remove_large_planes_indices(pts, plane_dist_thresh=plane_dist_thresh, max_planes=max_planes)
            pts = pts[keep_idx]
            inten = inten[keep_idx] if len(inten) == len(keep_idx) else inten[:len(pts)]
            m, keys = static_filter.mask(pts)
            pts = pts[m]
            inten = inten[m] if len(inten) == len(m) else inten[:len(pts)]
            static_filter.update(keys)
        if enable_stat_filter:
            pts, inten = _apply_statistical_filter(pts, inten, nb_neighbors=50, std_ratio=1.0)
        if enable_wall_removal:
            pts, inten = _remove_walls_by_dbscan(pts, inten, eps=eps, min_points=min_points, ratio_low=0.25, ratio_high=0.9, intensity_thresh=30.0)
        if enable_ground_removal:
            idx_h = _remove_horizontal_planes(pts, z_ground_thresh=0.3, table_low=0.5, table_high=1.0, plane_dist_thresh=plane_dist_thresh)
            pts = pts[idx_h]
            inten = inten[idx_h] if len(inten) == len(idx_h) else inten[:len(pts)]
        pts, inten = voxel_downsample_with_intensity(pts, inten, voxel_size)
        t2 = time.time()
        pts = denoise_radius(pts, nb_points=10, radius=0.3)
        if pca_align_enable:
            pts = pca_align(pts)
        if len(pts) > 30000:
            ridx = np.random.choice(len(pts), 30000, replace=False)
            pts = pts[ridx]
            inten = inten[ridx] if len(inten) == len(ridx) else inten[:len(pts)]
        if len(pts) != len(inten):
            inten = inten[:len(pts)] if len(inten) > len(pts) else np.pad(inten, (0, len(pts)-len(inten)), constant_values=1.0)
        t3 = time.time()
        labels = cluster_hdbscan(pts, min_points=min_points)
        if len(pts) > 0:
            buf_sample = pts
            if len(buf_sample) > 1000:
                ridx = np.random.choice(len(buf_sample), 1000, replace=False)
                buf_sample = buf_sample[ridx]
            buf_points.append(buf_sample)
            if len(buf_points) > max_buf_frames:
                buf_points.pop(0)
        if room_box:
            vis.remove_geometry(room_box, reset_bounding_box=False)
            room_box = None
        t4 = time.time()
        rb = compute_room_bounds_from_buffer(buf_points)
        if rb is not None:
            room_bounds = rb
            shrunk = shrink_room_bounds(room_bounds, margin=0.5)
            if shrunk is not None:
                roi_current = shrunk
            room_box = build_room_box_lineset(room_bounds, color=(0.0,1.0,0.0))
            if room_box:
                vis.add_geometry(room_box, reset_bounding_box=False)
        frame_id = idx
        t5 = time.time()
        tracker.update(pts, labels, frame_idx=frame_id)
        pcd.points = o3d.utility.Vector3dVector(pts)
        pcd.colors = o3d.utility.Vector3dVector(intensity_to_colors(inten))
        vis.update_geometry(pcd)
        if bbox_lineset:
            vis.remove_geometry(bbox_lineset, reset_bounding_box=False)
            bbox_lineset = None
        behavior_tags = {}
        if enable_behavior:
            behavior_tags = _update_behaviors(tracker.tracks, pos_hist, height_hist, fps=fps)
        bbox_lineset = get_behavior_bbox_lineset(tracker.tracks, behavior_tags) if enable_behavior else get_tracker_bbox_lineset(tracker.tracks)
        if bbox_lineset:
            vis.add_geometry(bbox_lineset, reset_bounding_box=False)
        if pred_lineset:
            vis.remove_geometry(pred_lineset, reset_bounding_box=False)
            pred_lineset = None
        pred_lineset = get_pred_bbox_lineset(tracker.tracks)
        if pred_lineset:
            vis.add_geometry(pred_lineset, reset_bounding_box=False)
        if ids_geom:
            vis.remove_geometry(ids_geom, reset_bounding_box=False)
            ids_geom = None
        ids_geom = get_tracker_ids_mesh(tracker.tracks)
        if ids_geom:
            vis.add_geometry(ids_geom, reset_bounding_box=False)
        if enable_behavior and behavior_tags:
            for tid, tag in behavior_tags.items():
                if tag:
                    print(f"frame {frame_id}: tid {tid} {tag}")
        vis.update_renderer()
        if fps > 0:
            time.sleep(max(0.0, 1.0 / fps))
        if (idx + 1) % 10 == 0:
            dt = 1000.0
            print(f"frame {idx + 1}/{len(frame_files)} | io:{(t1-t0)*dt:.1f}ms planes+static:{(t2-t1)*dt:.1f}ms denoise:{(t3-t2)*dt:.1f}ms cluster:{(t4-t3)*dt:.1f}ms room:{(t5-t4)*dt:.1f}ms track:{(time.time()-t5)*dt:.1f}ms")
    if save_room_box and room_bounds is not None and work_dir:
        try:
            np.save(os.path.join(work_dir, "room_bounds.npy"), room_bounds, allow_pickle=True)
        except Exception:
            pass
    try:
        import json
        rep = tracker.get_report() if hasattr(tracker, 'get_report') else {}
        with open(os.path.join(work_dir, "mota_report.json"), "w", encoding="utf-8") as fw:
            json.dump(rep, fw, ensure_ascii=False, indent=2)
    except Exception:
        pass
    vis.destroy_window()

def main():
    parser = argparse.ArgumentParser(description="Realtime voxel clustering and tracking visualization")
    parser.add_argument("--input_dir", type=str, default=None)
    parser.add_argument("--work_dir", type=str, default=None)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--voxel_size", type=float, default=0.05)
    parser.add_argument("--eps", type=float, default=0.4)
    parser.add_argument("--min_points", type=int, default=10)
    parser.add_argument("--z_min", type=float, default=0.3)
    parser.add_argument("--z_max", type=float, default=2.2)
    parser.add_argument("--roi", type=str, default="auto")
    parser.add_argument("--keep_temp", type=lambda x: str(x).lower() in ["1","true","yes"], default=False)
    parser.add_argument("--save_room_box", type=lambda x: str(x).lower() in ["1","true","yes"], default=True)
    parser.add_argument("--pca_align", type=lambda x: str(x).lower() in ["1","true","yes"], default=False)
    parser.add_argument("--max_planes", type=int, default=5)
    parser.add_argument("--plane_dist_thresh", type=float, default=0.15)
    parser.add_argument("--enable_behavior", type=lambda x: str(x).lower() in ["1","true","yes"], default=True)
    parser.add_argument("--enable_wall_removal", type=lambda x: str(x).lower() in ["1","true","yes"], default=True)
    parser.add_argument("--enable_ground_removal", type=lambda x: str(x).lower() in ["1","true","yes"], default=True)
    parser.add_argument("--enable_stat_filter", type=lambda x: str(x).lower() in ["1","true","yes"], default=True)
    args = parser.parse_args()
    input_dir = args.input_dir
    if not input_dir:
        try:
            input_dir = input("未处理CSV文件夹路径: ").strip().strip('"')
        except Exception:
            input_dir = None
    if not input_dir or not os.path.exists(input_dir):
        print("Invalid input_dir")
        return
    roi = None
    if args.roi == "auto":
        roi = {'x': (-10, 10), 'y': (-10, 10), 'z': (-5, 10)}
    else:
        try:
            parts = [float(x) for x in args.roi.split(',')]
            if len(parts) == 6:
                roi = {'x': (parts[0], parts[1]), 'y': (parts[2], parts[3]), 'z': (parts[4], parts[5])}
        except Exception:
            roi = None
    work_dir = args.work_dir
    if not work_dir:
        work_dir = os.path.join(input_dir, ".tmp_voxelviz")
    os.makedirs(work_dir, exist_ok=True)
    def _cleanup():
        if not args.keep_temp and os.path.exists(work_dir):
            try:
                shutil.rmtree(work_dir, ignore_errors=True)
            except Exception:
                pass
    atexit.register(_cleanup)
    frames = list_frame_files(input_dir)
    visualize_loop(frames, args.fps, roi, args.z_min, args.z_max, args.voxel_size, args.eps, args.min_points, args.save_room_box, work_dir, pca_align_enable=args.pca_align, max_planes=args.max_planes, plane_dist_thresh=args.plane_dist_thresh, enable_behavior=args.enable_behavior, enable_wall_removal=args.enable_wall_removal, enable_ground_removal=args.enable_ground_removal, enable_stat_filter=args.enable_stat_filter)
    if not args.keep_temp and os.path.exists(work_dir):
        try:
            shutil.rmtree(work_dir, ignore_errors=True)
        except Exception:
            pass

if __name__ == "__main__":
    main()
