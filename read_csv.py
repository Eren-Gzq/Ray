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

def filter_points_roi(points, intensity, roi):
    if roi is None:
        return points, intensity
        
    mask = np.ones(points.shape[0], dtype=bool)
    if 'x' in roi:
        mask &= (points[:, 0] >= roi['x'][0]) & (points[:, 0] <= roi['x'][1])
    if 'y' in roi:
        mask &= (points[:, 1] >= roi['y'][0]) & (points[:, 1] <= roi['y'][1])
    if 'z' in roi:
        mask &= (points[:, 2] >= roi['z'][0]) & (points[:, 2] <= roi['z'][1])
    
    return points[mask], intensity[mask]

def read_csv_to_pointcloud(filename, roi=None, cmap='jet', lightness=0.5):
    points, intensity = load_points_and_intensity(filename)
    
    if roi is not None:
        points, intensity = filter_points_roi(points, intensity, roi)
        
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

def visualize_frames(frame_files, fps=10.0, roi=None, cmap='jet', lightness=0.5):
    if not frame_files:
        return

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="Frames")
    vis.get_render_option().background_color = np.asarray([0, 0, 0])
    vis.get_render_option().point_size = 1.0  # Ensure points are fine
    
    pcd = read_csv_to_pointcloud(frame_files[0], roi=roi, cmap=cmap, lightness=lightness)
    vis.add_geometry(pcd)
    
    # Set initial view if needed, or just let user control
    # vis.get_view_control().set_zoom(0.8)
    
    for f in frame_files[1:]:
        npcd = read_csv_to_pointcloud(f, roi=roi, cmap=cmap, lightness=lightness)
        pcd.points = npcd.points
        pcd.colors = npcd.colors
        vis.update_geometry(pcd)
        vis.poll_events()
        vis.update_renderer()
        if fps > 0:
            time.sleep(max(0.0, 1.0 / fps))
            
    vis.destroy_window()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default=os.path.join(os.getcwd(), "7"))
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--limit", type=int, default=0)
    # ROI defaults to 'auto' behavior (central room) unless specified otherwise
    parser.add_argument("--roi", type=str, default="auto", help="Region of interest: 'auto' or 'xmin,xmax,ymin,ymax,zmin,zmax'")
    parser.add_argument("--cmap", type=str, default="jet", help="Colormap name")
    parser.add_argument("--lightness", type=float, default=0.5, help="Lightness adjustment (0.0 to 1.0)")
    
    args = parser.parse_args()
    
    roi = None
    if args.roi == "auto":
        roi = {'x': (-10, 10), 'y': (-10, 10), 'z': (-5, 10)}
    elif args.roi:
        try:
            parts = [float(x) for x in args.roi.split(',')]
            if len(parts) == 6:
                roi = {'x': (parts[0], parts[1]), 'y': (parts[2], parts[3]), 'z': (parts[4], parts[5])}
        except ValueError:
            print("Invalid ROI format. Ignoring.")

    frame_files = list_frame_files(args.dir)
    if args.limit and args.limit > 0:
        frame_files = frame_files[:args.limit]
        
    print(f"Loaded {len(frame_files)} frames.")
    visualize_frames(frame_files, fps=args.fps, roi=roi, cmap=args.cmap, lightness=args.lightness)

if __name__ == "__main__":
    main()
