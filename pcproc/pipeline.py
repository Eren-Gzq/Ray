import os
import time
import numpy as np
from .filters import filter_points_np
from .walls import remove_walls
from .ground import remove_ground_table
from .clustering import cluster_people, voxel_downsample
from .room_filter import RoomFilter

class Pipeline:
    """
    Main processing pipeline for point cloud data.
    """
    def __init__(self, cfg):
        self.cfg = cfg
        self.last_timings = {}
        self.last_labels = None
        self.max_points_visual = int(cfg.get('max_points_visual', 30000))
        
        # Spatial Learning
        # Calibration frames set to 20 (Frames 6-25) to ensure stable background removal learning
        self.room_filter = RoomFilter(calibration_frames=20)
        self.room_filter.set_hints(
            radar_inverted=cfg.get('radar_inverted', False)
        )
        self.frame_counter = 0

    def process_frame(self, points, intensity, return_removed=False, return_stages=False):
        # Increment frame counter immediately
        self.frame_counter += 1
        
        # Stages storage
        stages = {}
        if return_stages:
            stages['raw'] = points.copy() # Stage 1: Raw

        # --- SKIP FIRST 5 FRAMES ---
        if self.frame_counter <= 5:
            empty_pts = np.empty((0, 3))
            empty_lbl = np.array([], dtype=np.int32)
            empty_int = np.array([])
            if return_stages:
                return {k: empty_pts for k in ['raw', 'filtered', 'no_bg', 'removed']} | {'clustered': (empty_pts, empty_lbl)}
            if return_removed:
                return empty_pts, empty_lbl, empty_int, empty_pts
            return empty_pts, empty_lbl, empty_int

        t0 = time.perf_counter()
        
        # 1. Coordinate Transform (Inverted Radar)
        if self.cfg.get('radar_inverted', False):
             points[:, 2] *= -1.0
        
        # 2. Early Voxel Downsampling (Optimization)
        voxel_size = float(self.cfg.get('cluster', {}).get('voxel_size', 0.0))
        if voxel_size > 0:
            points = voxel_downsample(points, voxel_size)
            intensity = np.ones(len(points), dtype=np.float64)

        # 3. Basic filtering (ROI, SOR)
        filters_cfg = self.cfg.get('filters', {}).copy()
        if self.room_filter.is_calibrated:
             # Disable SOR for speed, rely on RoomFilter crop
             filters_cfg['enable_sor'] = False
             
        pts, inten = filter_points_np(points, intensity, filters_cfg)
        
        if return_stages:
            stages['filtered'] = pts.copy() # Stage 2: Filtered

        t1 = time.perf_counter()
        
        # 4. Background Removal (Walls/Ground) & Calibration
        removed_points_list = []
        
        calib_start = 6
        calib_end = 25
        
        # If calibrated, use FAST crop
        if self.room_filter.is_calibrated:
            pts_filtered, mask = self.room_filter.filter(pts)
            removed_points_list.append(pts[~mask])
            pts = pts_filtered
            if len(inten) != len(pts):
                 inten = np.zeros(len(pts))
            t2 = t1 
            t3 = t1
        else:
            # Learning Phase: Use expensive RANSAC to clean points
            # Wall Removal
            if self.cfg.get('enable_walls', True):
                keep_w, report_w = remove_walls(pts, self.cfg.get('walls', {}))
                mask_w = np.zeros(len(pts), dtype=bool)
                mask_w[keep_w] = True
                removed_points_list.append(pts[~mask_w])
                pts = pts[keep_w]
                inten = inten[keep_w] if len(inten) == len(keep_w) else inten[:len(pts)]
            t2 = time.perf_counter()
            
            # Ground Removal
            if self.cfg.get('enable_ground', True):
                keep_g, report_g = remove_ground_table(pts, self.cfg.get('ground', {}))
                mask_g = np.zeros(len(pts), dtype=bool)
                mask_g[keep_g] = True
                removed_points_list.append(pts[~mask_g])
                pts = pts[keep_g]
                inten = inten[keep_g] if len(inten) == len(keep_g) else inten[:len(pts)]
            t3 = time.perf_counter()
            
            # Collect CLEANED points for calibration
            if calib_start <= self.frame_counter <= calib_end:
                 self.room_filter.add_calibration_frame(pts)
            elif self.frame_counter == (calib_end + 1):
                 self.room_filter.compute_bounds()
                 print(f"[Pipeline] Room calibrated: {self.room_filter.get_room_box()}")

        if return_stages:
            stages['no_bg'] = pts.copy() # Stage 3: No Background

        # 5. Clustering
        proc_pts, labels = cluster_people(pts, self.cfg.get('cluster', {}))
        t4 = time.perf_counter()
        
        if return_stages:
            stages['clustered'] = (proc_pts, labels) # Stage 4: Clustered
        
        # Visual Downsampling
        if len(proc_pts) > self.max_points_visual:
            idx = np.random.choice(len(proc_pts), self.max_points_visual, replace=False)
            proc_pts = proc_pts[idx]
            labels = labels[idx]
            
        self.last_labels = labels
        self.last_timings = {
            'frame': self.frame_counter,
            'filter_ms': (t1 - t0) * 1000.0,
            'walls_ms': (t2 - t1) * 1000.0,
            'ground_ms': (t3 - t2) * 1000.0,
            'cluster_ms': (t4 - t3) * 1000.0,
            'total_ms': (t4 - t0) * 1000.0,
            'in_points': int(len(points)),
            'out_points': int(len(proc_pts))
        }
        
        if len(proc_pts) > 0:
            proc_pts = np.round(proc_pts, 4)
        
        if removed_points_list:
            removed_pts = np.vstack(removed_points_list)
            if len(removed_pts) > 10000:
                 idx = np.random.choice(len(removed_pts), 10000, replace=False)
                 removed_pts = removed_pts[idx]
            removed_pts = np.round(removed_pts, 4)
        else:
            removed_pts = np.empty((0,3))

        if return_stages:
            stages['removed'] = removed_pts
            return stages
            
        if return_removed:
            return proc_pts, labels, inten, removed_pts
            
        return proc_pts, labels, inten
