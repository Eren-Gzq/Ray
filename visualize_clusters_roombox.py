"""
visualize_clusters_roombox.py - 聚类结果与房间线框可视化脚本

核心功能：
- 展示聚类点云并以绿色LineSet勾勒房间长方体线框，支持暂停
- 房间边界可由预存文件或从背景目录采样分位数估计

关键接口：
- build_room_box_lineset(bounds: dict, color: tuple): 返回LineSet线框
- visualize_frames_roombox(frame_files: list, fps: float, lightness: float, background_dir: str, use_global_bounds: bool, fast_mode: bool): 自动播放

参数规范：
- fps: 播放帧率，默认10
- global_bounds: 是否按全局边界对齐视角
- background_dir: 用于估计房间边界的CSV目录

修改记录：
v1.1 增加文件头说明与关键接口规范，保持旧版房间点云脚本不变
"""
import numpy as np
import glob
import os
import argparse
import time
import open3d as o3d
import matplotlib.pyplot as plt

"""
聚类 + 房间线框可视化

功能概述：
- 展示聚类结果（不同簇不同颜色），用绿色线条勾勒房间长方体轮廓。
- 不恢复原始房间点云，专注于目标与房间范围的关系。
- 支持空格键暂停/恢复；支持加速开关与可选全局边界计算。

房间边界来源：
1) 优先加载项目根目录的 room_bounds.npy；
2) 若不存在，则从 background_dir 采样前若干帧计算边界（1%~99%分位）。

与旧功能关系：
- 旧版“补回房间点云”的脚本为 visualize_clusters2.py，保留可选；本脚本仅使用线框。
"""

def list_frame_files(dirpath):
    pattern = os.path.join(dirpath, "* (Frame *).csv")
    files = glob.glob(pattern)
    if not files:
        files = glob.glob(os.path.join(dirpath, "*.csv"))
    files.sort()
    return files

def load_points_and_cluster(filename):
    try:
        import pandas as pd
        df = pd.read_csv(filename,
                         usecols=['Point_X', 'Point_Y', 'Point_Z', 'cluster'],
                         engine='python',
                         on_bad_lines='skip',
                         low_memory=False)
        points = df[['Point_X', 'Point_Y', 'Point_Z']].to_numpy(dtype=np.float64)
        cluster = df['cluster'].to_numpy(dtype=np.int32)
        return points, cluster
    except Exception:
        pass
    try:
        import csv
        with open(filename, 'r', encoding='utf-8', newline='') as f:
            reader = csv.reader(f)
            header = next(reader)
            header = [h.strip() for h in header]
            name_to_idx = {name: i for i, name in enumerate(header)}
            idx_x = name_to_idx.get('Point_X')
            idx_y = name_to_idx.get('Point_Y')
            idx_z = name_to_idx.get('Point_Z')
            idx_c = name_to_idx.get('cluster')
            if idx_x is None or idx_y is None or idx_z is None:
                return np.empty((0,3), dtype=np.float64), np.empty((0,), dtype=np.int32)
            pts = []
            cls = []
            for row in reader:
                try:
                    x = float(row[idx_x]); y = float(row[idx_y]); z = float(row[idx_z])
                    if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(z)):
                        continue
                    pts.append((x, y, z))
                    c = int(float(row[idx_c])) if idx_c is not None else 0
                    cls.append(c)
                except Exception:
                    continue
            if len(pts) == 0:
                return np.empty((0,3), dtype=np.float64), np.empty((0,), dtype=np.int32)
            points = np.asarray(pts, dtype=np.float64)
            cluster = np.asarray(cls, dtype=np.int32)
            return points, cluster
    except Exception:
        pass
    return np.empty((0,3), dtype=np.float64), np.empty((0,), dtype=np.int32)

def make_cluster_colors(labels, lightness=0.5):
    colors = np.zeros((len(labels), 3))
    noise_mask = (labels == -1)
    colors[noise_mask] = [0.2, 0.2, 0.2]
    cluster_mask = ~noise_mask
    if np.any(cluster_mask):
        cluster_labels = labels[cluster_mask]
        cmap = plt.get_cmap("tab20")
        normalized = (cluster_labels % 20) / 19.0
        mapped = cmap(normalized)[:, :3]
        colors[cluster_mask] = mapped
    if lightness > 0:
        colors[noise_mask] = colors[noise_mask] * (1 - lightness) + lightness
    return colors

def read_csv_to_pointcloud(filename, lightness=0.5):
    points, labels = load_points_and_cluster(filename)
    if points.ndim != 2 or (points.shape[0] > 0 and points.shape[1] != 3):
        points = np.empty((0,3), dtype=np.float64)
        labels = np.empty((0,), dtype=np.int32)
    if len(labels) != len(points):
        labels = np.zeros(len(points), dtype=np.int32)
    colors = make_cluster_colors(labels, lightness=lightness)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd, labels

def compute_room_bounds_from_points(points):
    if len(points) == 0:
        return {'x': (0,0), 'y': (0,0), 'z': (0,0)}
    return {
        'x': (np.percentile(points[:,0], 1), np.percentile(points[:,0], 99)),
        'y': (np.percentile(points[:,1], 1), np.percentile(points[:,1], 99)),
        'z': (np.percentile(points[:,2], 1), np.percentile(points[:,2], 99)),
    }

def compute_room_bounds_from_dir(background_dir, sample_frames=20):
    files = list_frame_files(background_dir)
    if not files:
        return {'x': (0,0), 'y': (0,0), 'z': (0,0)}
    step = max(1, len(files)//sample_frames)
    all_pts = []
    for i in range(0, len(files), step):
        pcd, _ = read_csv_to_pointcloud(files[i], lightness=0.0)
        pts = np.asarray(pcd.points)
        if len(pts) > 0:
            if len(pts) > 1000:
                idx = np.random.choice(len(pts), 1000, replace=False)
                pts = pts[idx]
            all_pts.append(pts)
        if len(all_pts) >= sample_frames:
            break
    if not all_pts:
        return {'x': (0,0), 'y': (0,0), 'z': (0,0)}
    all_pts = np.vstack(all_pts)
    return compute_room_bounds_from_points(all_pts)

def build_room_box_lineset(bounds, color=(0.0, 1.0, 0.0)):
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

def visualize_frames_roombox(frame_files, fps=10.0, lightness=0.5,
                             background_dir=None,
                             use_global_bounds=True,
                             fast_mode=False):
    if not frame_files:
        return

    paused = False
    def _toggle_pause(v):
        nonlocal paused
        paused = not paused
        return False

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(window_name="Clusters + Room Box")
    vis.get_render_option().background_color = np.asarray([0, 0, 0])
    vis.get_render_option().point_size = 1.0
    vis.register_key_callback(32, _toggle_pause)

    # 起始非空帧
    start_idx = 0
    pcd, labels = read_csv_to_pointcloud(frame_files[0], lightness=lightness)
    if len(np.asarray(pcd.points)) == 0:
        for i, f in enumerate(frame_files):
            npcd, nlabels = read_csv_to_pointcloud(f, lightness=lightness)
            if len(np.asarray(npcd.points)) > 0:
                start_idx = i
                pcd = npcd
                labels = nlabels
                break
        if len(np.asarray(pcd.points)) == 0:
            return

    vis.add_geometry(pcd)

    # 全局边界（可选）
    has_bounds = False
    if use_global_bounds:
        step = max(1, len(frame_files)//20)
        samples = []
        for i in range(0, len(frame_files), step):
            pts, _ = load_points_and_cluster(frame_files[i])
            if len(pts) > 0:
                if len(pts) > 1000:
                    idx = np.random.choice(len(pts), 1000, replace=False)
                    pts = pts[idx]
                samples.append(pts)
        if samples:
            g = np.vstack(samples)
            if len(g) > 0:
                center = np.median(g, axis=0)
                min_b = np.percentile(g, 1, axis=0)
                max_b = np.percentile(g, 99, axis=0)
                view = vis.get_view_control()
                view.set_lookat(center)
                dummy = o3d.geometry.PointCloud()
                dummy.points = o3d.utility.Vector3dVector(np.vstack([min_b, max_b]))
                vis.add_geometry(dummy)
                vis.reset_view_point(True)
                vis.remove_geometry(dummy, reset_bounding_box=False)
                view.set_zoom(0.6)
                has_bounds = True

    # 房间线框
    room_bounds = None
    rb_path = os.path.join(os.getcwd(), 'room_bounds.npy')
    if os.path.exists(rb_path):
        try:
            room_bounds = np.load(rb_path, allow_pickle=True).item()
        except Exception:
            room_bounds = None
    if room_bounds is None and background_dir and os.path.exists(background_dir):
        room_bounds = compute_room_bounds_from_dir(background_dir)
    room_box = None
    if room_bounds:
        room_box = build_room_box_lineset(room_bounds, color=(0.0,1.0,0.0))
        vis.add_geometry(room_box)

    # fast_mode
    if fast_mode:
        use_global_bounds = False

    for i, f in enumerate(frame_files[start_idx:], start=start_idx):
        if not vis.poll_events():
            break
        if paused:
            while paused:
                if not vis.poll_events():
                    vis.destroy_window()
                    return
                vis.update_renderer()
                time.sleep(0.01)

        npcd, nlabels = read_csv_to_pointcloud(f, lightness=lightness)
        pcd.points = npcd.points
        pcd.colors = npcd.colors
        vis.update_geometry(pcd)

        vis.update_renderer()
        if fps > 0:
            time.sleep(1.0 / fps)

    vis.destroy_window()

def main():
    parser = argparse.ArgumentParser(description="Clusters + Room Box Visualization")
    parser.add_argument("--dir", required=False, default=os.path.join(os.getcwd(), "7_clustered"))
    parser.add_argument("--background_dir", required=False, default=os.path.join(os.getcwd(), "7_filtered"))
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--lightness", type=float, default=0.5)
    parser.add_argument("--global_bounds", type=lambda x: str(x).lower() in ["1","true","yes"], default=True)
    parser.add_argument("--fast_mode", type=lambda x: str(x).lower() in ["1","true","yes"], default=False)
    args = parser.parse_args()

    frames = list_frame_files(args.dir)
    visualize_frames_roombox(frames,
                             fps=args.fps,
                             lightness=args.lightness,
                             background_dir=args.background_dir,
                             use_global_bounds=args.global_bounds,
                             fast_mode=args.fast_mode)

if __name__ == "__main__":
    main()
