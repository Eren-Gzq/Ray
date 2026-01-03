"""
visualize_csv.py - 普通CSV点云的强度着色可视化脚本

核心功能：
- 展示包含 intensity 列的CSV点云，支持强度渐变与亮度调整
- 自动计算全局边界并设置视角

关键接口：
- read_csv_to_pointcloud(filename: str, cmap: str, lightness: float): 返回点云几何
- visualize_frames(frame_files: list, fps: float, cmap: str, lightness: float): 播放序列

参数规范：
- cmap: 颜色映射名（jet/viridis等）
- lightness: [0,1] 与白色混合比，默认0.5

修改记录：
v1.1 增加文件头说明与关键接口规范
"""
import numpy as np
import glob
import os
import argparse
import time
import open3d as o3d
import matplotlib.pyplot as plt

def load_points_and_intensity(filename):
    try:
        import pandas as pd
        df = pd.read_csv(filename, usecols=['Point_X', 'Point_Y', 'Point_Z', 'intensity'])
        points = df[['Point_X', 'Point_Y', 'Point_Z']].to_numpy(dtype=np.float64)
        intensity = df['intensity'].to_numpy(dtype=np.float64)
    except Exception:
        data = np.genfromtxt(filename, delimiter=',', names=True, dtype=None, encoding='utf-8')
        points = np.stack([data['Point_X'], data['Point_Y'], data['Point_Z']], axis=1).astype(np.float64)
        intensity = data['intensity'].astype(np.float64)
    return points, intensity

def make_colors(intensity, cmap_name='jet', lightness=0.5):
    intensity = np.asarray(intensity, dtype=np.float64).reshape(-1)
    if intensity.size == 0:
        return np.zeros((0, 3))
        
    # Robust normalization
    min_v = np.percentile(intensity, 1)
    max_v = np.percentile(intensity, 99)
    intensity = np.clip(intensity, min_v, max_v)
    
    if max_v - min_v > 1e-6:
        norm = (intensity - min_v) / (max_v - min_v)
    else:
        norm = np.zeros_like(intensity)
    
    cmap = plt.get_cmap(cmap_name)
    colors = cmap(norm)[:, :3]
    
    # Apply lightness adjustment (mix with white)
    if lightness > 0:
        lightness = np.clip(lightness, 0.0, 1.0)
        colors = colors * (1 - lightness) + lightness
        
    return colors

def read_csv_to_pointcloud(filename, cmap='jet', lightness=0.5):
    points, intensity = load_points_and_intensity(filename)
    
    colors = make_colors(intensity, cmap, lightness)
    
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd

def list_frame_files(dirpath):
    pattern = os.path.join(dirpath, "* (Frame *).csv")
    files = glob.glob(pattern)
    files.sort()
    return files

def visualize_frames(frame_files, fps=10.0, cmap='jet', lightness=0.5):
    if not frame_files:
        return

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="Filtered Frames")
    vis.get_render_option().background_color = np.asarray([0, 0, 0])
    vis.get_render_option().point_size = 1.0
    
    pcd = read_csv_to_pointcloud(frame_files[0], cmap=cmap, lightness=lightness)
    vis.add_geometry(pcd)
    
    # Reset view to fit all geometries
    vis.reset_view_point(True)
    
    # Allow free zoom by adjusting clipping planes
    view_ctl = vis.get_view_control()
    view_ctl.set_constant_z_far(100000.0)
    view_ctl.set_constant_z_near(0.001)

    # Calculate robust global bounding box from a subset of frames
    # to ensure the camera covers the entire motion sequence
    print("Calculating global bounds...")
    all_points = []
    step = max(1, len(frame_files) // 20) # Sample 20 frames max
    for i in range(0, len(frame_files), step):
        pts, _ = load_points_and_intensity(frame_files[i])
        if len(pts) > 0:
            # Downsample large clouds for speed
            if len(pts) > 1000:
                indices = np.random.choice(len(pts), 1000, replace=False)
                pts = pts[indices]
            all_points.append(pts)
            
    if all_points:
        global_points = np.vstack(all_points)
        median_center = np.median(global_points, axis=0)
        
        # Calculate robust extent
        min_bound = np.percentile(global_points, 1, axis=0)
        max_bound = np.percentile(global_points, 99, axis=0)
        
        # Set view based on global bounds
        view_ctl.set_lookat(median_center)
        
        # Fit to bounds manually (reset_view_point uses current geometry only)
        # We can trick it by creating a dummy point cloud with the global bounds
        dummy_pcd = o3d.geometry.PointCloud()
        dummy_points = np.vstack([min_bound, max_bound])
        dummy_pcd.points = o3d.utility.Vector3dVector(dummy_points)
        
        # Add dummy geometry, reset view, then remove it
        vis.add_geometry(dummy_pcd)
        vis.reset_view_point(True)
        vis.remove_geometry(dummy_pcd, reset_bounding_box=False)
        
        # Apply zoom out for safety
        view_ctl.set_zoom(0.6)
        print("Camera set to global bounds.")
    else:
        vis.reset_view_point(True)



    
    for f in frame_files[1:]:
        # Check if window is closed
        if not vis.poll_events():
            return
            
        npcd = read_csv_to_pointcloud(f, lightness=lightness)
        pcd.points = npcd.points
        pcd.colors = npcd.colors
        vis.update_geometry(pcd)
        vis.update_renderer()
        
        if fps > 0:
            frame_delay = 1.0 / fps
            start_t = time.time()
            while time.time() - start_t < frame_delay:
                if not vis.poll_events():
                    return
                time.sleep(0.005)

            
    # Keep window open for interaction
    while vis.poll_events():
        vis.update_renderer()
        time.sleep(0.01)
            
    vis.destroy_window()

def main():
    parser = argparse.ArgumentParser(description="Visualize filtered CSV frames.")
    parser.add_argument("--dir", default=os.path.join(os.getcwd(), "7_filtered"), help="Directory containing filtered CSV frames.")
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--cmap", type=str, default="jet", help="Colormap name")
    parser.add_argument("--lightness", type=float, default=0.5, help="Lightness adjustment (0.0 to 1.0)")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.dir):
        print(f"Error: Directory '{args.dir}' does not exist. Please run generate_filtered_csv.py first.")
        return

    frame_files = list_frame_files(args.dir)
    if not frame_files:
        print(f"No frame files found in '{args.dir}'.")
        return

    if args.limit and args.limit > 0:
        frame_files = frame_files[:args.limit]
        
    print(f"Loaded {len(frame_files)} frames from {args.dir}.")
    visualize_frames(frame_files, fps=args.fps, cmap=args.cmap, lightness=args.lightness)

if __name__ == "__main__":
    main()
