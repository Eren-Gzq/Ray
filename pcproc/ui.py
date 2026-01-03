import numpy as np
import open3d as o3d
from .pipeline import Pipeline
from visualize_clusters2 import IndoorTracker, get_tracker_bbox_lineset

def run_ui(points_seq, intensity_seq, cfg):
    pipeline = Pipeline(cfg)
    tracker = IndoorTracker()
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="PcProc")
    show_raw = bool(cfg.get("show_raw", False))
    pcd_proc = o3d.geometry.PointCloud()
    if show_raw:
        pcd_raw = o3d.geometry.PointCloud()
        vis.add_geometry(pcd_raw)
    vis.add_geometry(pcd_proc)
    bbox_ls = None
    for i, (pts, inten) in enumerate(zip(points_seq, intensity_seq)):
        if show_raw:
            pcd_raw.points = o3d.utility.Vector3dVector(pts)
            rc = np.empty((len(pts),3), dtype=np.float64)
            rc[:] = [0.3,0.3,0.3]
            pcd_raw.colors = o3d.utility.Vector3dVector(rc)
        proc_pts, labels, inten_out = pipeline.process_frame(pts, inten)
        pcd_proc.points = o3d.utility.Vector3dVector(proc_pts)
        colors = np.empty((len(proc_pts),3), dtype=np.float64)
        colors[:] = [0.8,0.8,0.2]
        pcd_proc.colors = o3d.utility.Vector3dVector(colors)
        tracker.update(proc_pts, labels, frame_idx=i)
        if bbox_ls:
            vis.remove_geometry(bbox_ls, reset_bounding_box=False)
            bbox_ls = None
        bbox_ls = get_tracker_bbox_lineset(tracker.tracks)
        if bbox_ls:
            vis.add_geometry(bbox_ls, reset_bounding_box=False)
        if show_raw:
            vis.update_geometry(pcd_raw)
        vis.update_geometry(pcd_proc)
        vis.poll_events()
        vis.update_renderer()
    vis.destroy_window()
