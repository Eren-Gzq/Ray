import numpy as np
import glob
import os
import argparse
import time
import open3d as o3d
import matplotlib.pyplot as plt
try:
    from scipy.optimize import linear_sum_assignment
except Exception:
    linear_sum_assignment = None
from collections import deque

class ObjectTracker:
    """
    A simple tracker that maintains object history to filter out jitter.
    """
    def __init__(self, history_len=10, smooth_window=3, motion_threshold=0.2, match_dist=1.0, min_points=10):
        self.next_id = 0
        # tracks: id -> {'history': deque of points, 'missed': int, 'is_moving': bool, 'consecutive_moves': int}
        self.tracks = {} 
        self.history_len = history_len
        self.smooth_window = smooth_window
        self.motion_threshold = motion_threshold # meters
        self.match_dist = match_dist # meters
        self.min_points = min_points

    def update(self, centroids, labels, point_counts):
        """
        Update tracks with current frame centroids.
        Returns: list of labels that are considered 'moving'.
        """
        # 1. Match centroids to existing tracks
        curr_ids = [-1] * len(centroids)
        used_tracks = set()
        
        if len(self.tracks) > 0 and len(centroids) > 0:
            track_ids = list(self.tracks.keys())
            # Get last known positions of tracks
            track_pos = np.array([self.tracks[tid]['history'][-1] for tid in track_ids])
            
            # Calculate distance matrix (Tracks x Centroids)
            # Use XY distance only
            curr_pos_xy = np.array(centroids)[:, :2]
            track_pos_xy = track_pos[:, :2]
            
            dists = np.linalg.norm(curr_pos_xy[None, :, :] - track_pos_xy[:, None, :], axis=2)
            
            # Greedy matching
            while True:
                if dists.size == 0:
                    break
                min_val = np.min(dists)
                if min_val > self.match_dist:
                    break
                
                t_idx, c_idx = np.unravel_index(np.argmin(dists), dists.shape)
                
                tid = track_ids[t_idx]
                curr_ids[c_idx] = tid
                used_tracks.add(tid)
                
                # Disable this track and centroid for further matching
                dists[t_idx, :] = np.inf
                dists[:, c_idx] = np.inf

        # 2. Update Tracks
        moving_labels = set()
        
        for i, centroid in enumerate(centroids):
            tid = curr_ids[i]
            lbl = labels[i]
            count = point_counts[i]
            
            if count < self.min_points:
                continue

            if tid == -1:
                # New track
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {
                    'history': deque([centroid], maxlen=self.history_len),
                    'missed': 0,
                    'is_moving': False,
                    'consecutive_moves': 0
                }
            else:
                # Update existing track
                self.tracks[tid]['history'].append(centroid)
                self.tracks[tid]['missed'] = 0
                
            # 3. Check Motion
            track = self.tracks[tid]
            history = list(track['history'])
            
            current_dist = 0.0
            if len(history) >= self.smooth_window + 1:
                # Calculate smoothed current position (last 3 frames)
                curr_smooth = np.mean(history[-self.smooth_window:], axis=0)
                
                # Calculate smoothed reference position (older frames)
                # e.g. if window=3, history_len=10. 
                # Look back 5 frames.
                lookback = min(len(history), 6) # Look back up to 6 frames
                if lookback > self.smooth_window:
                    # Use frames from -lookback to -(lookback-window)
                    # e.g. -6 to -3
                    ref_smooth = np.mean(history[-lookback : -lookback + self.smooth_window], axis=0)
                    
                    current_dist = np.linalg.norm(curr_smooth[:2] - ref_smooth[:2]) # XY dist
            
            # Consecutive Check: Need 3 consecutive frames of motion > threshold
            if current_dist > self.motion_threshold:
                track['consecutive_moves'] += 1
            else:
                track['consecutive_moves'] = max(0, track['consecutive_moves'] - 1) # Decay
                
            if track['consecutive_moves'] >= 3:
                track['is_moving'] = True
            elif track['consecutive_moves'] == 0:
                track['is_moving'] = False
            
            # Debug print for first few tracks to see jitter
            # if tid < 5:
            #     print(f"Track {tid}: dist={current_dist:.3f}, cons={track['consecutive_moves']}, moving={track['is_moving']}")
            
            if track['is_moving']:
                moving_labels.add(lbl)

        # 4. Remove lost tracks
        tids_to_remove = []
        for tid in self.tracks:
            if tid not in used_tracks:
                self.tracks[tid]['missed'] += 1
                if self.tracks[tid]['missed'] > 5:
                    tids_to_remove.append(tid)
        
        for tid in tids_to_remove:
            del self.tracks[tid]
            
        return moving_labels

class IndoorTracker:
    def __init__(self, match_dist=1.0, min_points=5, min_hits=6, max_age=30, static_thresh=0.25):
        self.next_id = 0
        self.match_dist = match_dist
        self.min_points = min_points
        self.min_hits = min_hits
        self.max_age = max_age
        self.static_thresh = static_thresh
        self.alpha_pos_move = 0.5
        self.alpha_dim_move = 0.05
        self.alpha_pos_static = 0.05
        self.alpha_dim_static = 0.01
        self.tracks = {}

    def update(self, points, labels):
        unique_labels = np.unique(labels)
        measurements = []
        for lbl in unique_labels:
            if lbl == -1:
                continue
            mask = (labels == lbl)
            c_points = points[mask]
            if len(c_points) < self.min_points:
                continue
            sub_pcd = o3d.geometry.PointCloud()
            sub_pcd.points = o3d.utility.Vector3dVector(c_points)
            sub_labels = np.array(sub_pcd.cluster_dbscan(eps=0.4, min_points=10, print_progress=False))
            if len(sub_labels) == 0:
                continue
            sub_unique = np.unique(sub_labels)
            for sub_lbl in sub_unique:
                if sub_lbl == -1:
                    continue
                sub_mask = (sub_labels == sub_lbl)
                sub_points = c_points[sub_mask]
                min_b = np.min(sub_points, axis=0)
                max_b = np.max(sub_points, axis=0)
                dims = max_b - min_b
                if max(dims[0], dims[1]) > 1.0:
                    inner_pcd = o3d.geometry.PointCloud()
                    inner_pcd.points = o3d.utility.Vector3dVector(sub_points)
                    inner_labels = np.array(inner_pcd.cluster_dbscan(eps=0.2, min_points=5, print_progress=False))
                    for i_lbl in np.unique(inner_labels):
                        if i_lbl == -1:
                            continue
                        i_mask = (inner_labels == i_lbl)
                        i_points = sub_points[i_mask]
                        if len(i_points) < self.min_points:
                            continue
                        i_min = np.min(i_points, axis=0)
                        i_max = np.max(i_points, axis=0)
                        measurements.append({'pos': (i_min + i_max) / 2.0, 'dims': i_max - i_min, 'label': lbl})
                else:
                    if len(sub_points) < self.min_points:
                        continue
                    measurements.append({'pos': (min_b + max_b) / 2.0, 'dims': dims, 'label': lbl})

        track_ids = list(self.tracks.keys())
        assigned_tracks = set()
        assigned_meas = set()
        if len(track_ids) > 0 and len(measurements) > 0:
            t_pos = np.array([self.tracks[tid]['pos'] for tid in track_ids])
            m_pos = np.array([m['pos'] for m in measurements])
            diff_pos = t_pos[:, None, :] - m_pos[None, :, :]
            dist_pos = np.linalg.norm(diff_pos, axis=2)
            t_dims = np.array([self.tracks[tid]['dims'] for tid in track_ids])
            m_dims = np.array([m['dims'] for m in measurements])
            diff_dims = t_dims[:, None, :] - m_dims[None, :, :]
            dist_dims = np.linalg.norm(diff_dims, axis=2)
            cost_matrix = dist_pos + 0.5 * dist_dims
            if linear_sum_assignment is not None:
                row_ind, col_ind = linear_sum_assignment(cost_matrix)
                pairs = list(zip(row_ind, col_ind))
            else:
                pairs = []
                used_r = set()
                used_c = set()
                flat = np.argsort(cost_matrix.reshape(-1))
                for idx in flat:
                    r = idx // cost_matrix.shape[1]
                    c = idx % cost_matrix.shape[1]
                    if r in used_r or c in used_c:
                        continue
                    pairs.append((r, c))
                    used_r.add(r)
                    used_c.add(c)
            for r, c in pairs:
                if dist_pos[r, c] < 2.0 and dist_dims[r, c] < 1.2:
                    tid = track_ids[r]
                    self.update_track_adaptive(tid, measurements[c])
                    assigned_tracks.add(tid)
                    assigned_meas.add(c)

        for m_idx, meas in enumerate(measurements):
            if m_idx not in assigned_meas:
                self.create_track(meas)

        to_remove = []
        for tid in self.tracks:
            if tid not in assigned_tracks:
                trk = self.tracks[tid]
                trk['missed'] += 1
                if not trk['is_static']:
                    trk['pos'] += trk['velocity'] * 0.5
                if trk['missed'] > self.max_age:
                    to_remove.append(tid)
        for tid in to_remove:
            del self.tracks[tid]
        return self.tracks

    def create_track(self, meas):
        self.tracks[self.next_id] = {
            'pos': meas['pos'],
            'dims': meas['dims'],
            'velocity': np.zeros(3),
            'hits': 1,
            'missed': 0,
            'label': meas['label'],
            'is_static': True,
            'anchor_pos': meas['pos'],
            'confirmed_human': False,
            'history': deque(maxlen=10),
            'state_counter': 0
        }
        self.next_id += 1

    def update_track_adaptive(self, tid, meas):
        track = self.tracks[tid]
        old_pos = track['pos'].copy()
        track['history'].append(meas['pos'][:2])
        is_moving_signal = False
        dist_from_anchor = np.linalg.norm(meas['pos'][:2] - track['anchor_pos'][:2])
        if len(track['history']) >= 5:
            hist_arr = np.array(track['history'])
            steps = np.linalg.norm(np.diff(hist_arr, axis=0), axis=1)
            total_path = np.sum(steps)
            net_disp = np.linalg.norm(hist_arr[-1] - hist_arr[0])
            efficiency = (net_disp / total_path) if total_path > 0 else 0
            if (dist_from_anchor > 0.25 and efficiency > 0.7) or (dist_from_anchor > 0.6 and efficiency > 0.3):
                is_moving_signal = True
            else:
                is_moving_signal = False
        else:
            if dist_from_anchor > 0.6:
                is_moving_signal = True
            else:
                is_moving_signal = False
        if track['is_static']:
            if is_moving_signal:
                track['state_counter'] += 1
                if track['state_counter'] >= 6:
                    track['is_static'] = False
                    track['confirmed_human'] = True
                    track['state_counter'] = 0
            else:
                track['state_counter'] = 0
        else:
            if not is_moving_signal:
                track['state_counter'] += 1
                if track['state_counter'] >= 8:
                    track['is_static'] = True
                    track['anchor_pos'] = track['pos']
                    track['state_counter'] = 0
                    track['velocity'] = np.zeros(3)
            else:
                track['state_counter'] = 0
        if track['is_static']:
            alpha_p = self.alpha_pos_static
            alpha_d = self.alpha_dim_static
        else:
            alpha_p = self.alpha_pos_move
            alpha_d = self.alpha_dim_move
        z_diff = abs(meas['pos'][2] - track['pos'][2])
        current_alpha_z = alpha_p
        if z_diff > 0.5 and not track['is_static']:
            current_alpha_z = 0.8
        elif track['is_static']:
            current_alpha_z = 0.01
        new_x = alpha_p * meas['pos'][0] + (1 - alpha_p) * track['pos'][0]
        new_y = alpha_p * meas['pos'][1] + (1 - alpha_p) * track['pos'][1]
        new_z = current_alpha_z * meas['pos'][2] + (1 - current_alpha_z) * track['pos'][2]
        track['pos'] = np.array([new_x, new_y, new_z])
        track['velocity'] = track['pos'] - old_pos
        new_dims = alpha_d * meas['dims'] + (1 - alpha_d) * track['dims']
        track['dims'] = new_dims
        track['hits'] += 1
        track['missed'] = 0
        track['label'] = meas['label']

def load_points_and_cluster(filename):
    try:
        import pandas as pd
        df = pd.read_csv(filename, usecols=['Point_X', 'Point_Y', 'Point_Z', 'cluster'])
        points = df[['Point_X', 'Point_Y', 'Point_Z']].to_numpy(dtype=np.float64)
        cluster = df['cluster'].to_numpy(dtype=np.int32)
    except Exception:
        # Fallback if cluster column missing or other error
        data = np.genfromtxt(filename, delimiter=',', names=True, dtype=None, encoding='utf-8')
        points = np.stack([data['Point_X'], data['Point_Y'], data['Point_Z']], axis=1).astype(np.float64)
        if 'cluster' in data.dtype.names:
            cluster = data['cluster'].astype(np.int32)
        else:
            cluster = np.zeros(len(points), dtype=np.int32)
    return points, cluster

def make_cluster_colors(labels, lightness=0.5):
    # Map labels to colors. 
    # -1 is noise (black or gray).
    # 0, 1, 2... are clusters (random or distinct colors).
    
    unique_labels = np.unique(labels)
    max_label = np.max(unique_labels) if len(unique_labels) > 0 else 0
    
    colors = np.zeros((len(labels), 3))
    
    # Noise: label -1
    noise_mask = (labels == -1)
    # Base noise color (dark gray)
    colors[noise_mask] = [0.2, 0.2, 0.2] 
    
    # Clusters
    cluster_mask = ~noise_mask
    if np.any(cluster_mask):
        cluster_labels = labels[cluster_mask]
        
        # Use a qualitative colormap like 'tab20'
        cmap = plt.get_cmap("tab20")
        
        # Map label integers to [0, 1]
        normalized_labels = (cluster_labels % 20) / 19.0 
        mapped_colors = cmap(normalized_labels)[:, :3]
        
        # Assign mapped colors to clusters
        colors[cluster_mask] = mapped_colors
    
    # Apply lightness adjustment ONLY to NOISE, keep clusters original color
    if lightness > 0:
        lightness = np.clip(lightness, 0.0, 1.0)
        # Mix noise with white
        colors[noise_mask] = colors[noise_mask] * (1 - lightness) + lightness
        
    return colors

def read_csv_to_pointcloud(filename, lightness=0.5):
    points, labels = load_points_and_cluster(filename)
    
    colors = make_cluster_colors(labels, lightness=lightness)
    
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd, labels

def get_cluster_bbox_lineset(points, labels, filter_labels=None):
    """
    Create a LineSet representing bounding boxes for all clusters (excluding noise).
    If filter_labels is provided, only create boxes for labels in that set.
    """
    unique_labels = np.unique(labels)
    
    box_points = []
    box_lines = []
    
    # Line indices for a box with 8 corners
    # 0-1, 1-2, 2-3, 3-0 (bottom face)
    # 4-5, 5-6, 6-7, 7-4 (top face)
    # 0-4, 1-5, 2-6, 3-7 (verticals)
    lines_pattern = [
        [0, 1], [1, 2], [2, 3], [3, 0],
        [4, 5], [5, 6], [6, 7], [7, 4],
        [0, 4], [1, 5], [2, 6], [3, 7]
    ]
    
    current_offset = 0
    
    for label in unique_labels:
        if label == -1:
            continue
        
        # Apply filter if provided
        if filter_labels is not None and label not in filter_labels:
            continue
            
        # Get points for this cluster
        cluster_points = points[labels == label]
        if len(cluster_points) < 2:
            continue
            
        min_bound = np.min(cluster_points, axis=0)
        max_bound = np.max(cluster_points, axis=0)
        
        # Create 8 corners
        # 0: min_x, min_y, min_z
        # 1: max_x, min_y, min_z
        # 2: max_x, max_y, min_z
        # 3: min_x, max_y, min_z
        # 4: min_x, min_y, max_z
        # 5: max_x, min_y, max_z
        # 6: max_x, max_y, max_z
        # 7: min_x, max_y, max_z
        
        corners = np.array([
            [min_bound[0], min_bound[1], min_bound[2]],
            [max_bound[0], min_bound[1], min_bound[2]],
            [max_bound[0], max_bound[1], min_bound[2]],
            [min_bound[0], max_bound[1], min_bound[2]],
            [min_bound[0], min_bound[1], max_bound[2]],
            [max_bound[0], min_bound[1], max_bound[2]],
            [max_bound[0], max_bound[1], max_bound[2]],
            [min_bound[0], max_bound[1], max_bound[2]]
        ])
        
        box_points.append(corners)
        
        # Add lines with offset
        for line in lines_pattern:
            box_lines.append([line[0] + current_offset, line[1] + current_offset])
            
        current_offset += 8
        
    if not box_points:
        return None
        
    all_points = np.vstack(box_points)
    all_lines = np.array(box_lines).astype(np.int32)
    
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(all_points)
    line_set.lines = o3d.utility.Vector2iVector(all_lines)
    
    # Set color to Green for all boxes
    colors = [[0.0, 1.0, 0.0] for _ in range(len(all_lines))]
    line_set.colors = o3d.utility.Vector3dVector(colors)
    
    return line_set

def get_tracker_ids_mesh(tracks):
    combined_mesh = o3d.geometry.TriangleMesh()
    has_text = False
    try:
        if not hasattr(o3d.t.geometry.TriangleMesh, 'create_text'):
            return None
    except Exception:
        return None
    scale_height = 0.4
    for tid, trk in tracks.items():
        if trk['hits'] < 5:
            continue
        if trk['missed'] > 0:
            continue
        if not trk.get('confirmed_human', False):
            continue
        cx, cy, cz = trk['pos']
        dx, dy, dz = trk['dims']
        id_str = str(tid)
        try:
            mesh_t = o3d.t.geometry.TriangleMesh.create_text(id_str, depth=0.6)
            mesh = mesh_t.to_legacy()
            bbox = mesh.get_axis_aligned_bounding_box()
            extent = bbox.get_extent()
            if extent[1] > 0:
                scale_factor = scale_height / extent[1]
                mesh.scale(scale_factor, center=(0, 0, 0))
            mesh.paint_uniform_color([0.0, 1.0, 1.0])
            R = mesh.get_rotation_matrix_from_xyz((-np.pi/6, 0, 0))
            mesh.rotate(R, center=(0, 0, 0))
            center = mesh.get_center()
            mesh.translate(-center)
            target_pos = np.array([cx, cy, cz + dz / 2.0 + 0.3])
            mesh.translate(target_pos)
            combined_mesh += mesh
            has_text = True
        except Exception:
            continue
    if not has_text:
        return None
    return combined_mesh

def get_tracker_bbox_lineset(tracks):
    box_points = []
    box_lines = []
    colors = []
    lines_pattern = [
        [0, 1], [1, 2], [2, 3], [3, 0],
        [4, 5], [5, 6], [6, 7], [7, 4],
        [0, 4], [1, 5], [2, 6], [3, 7]
    ]
    current_offset = 0
    for tid, trk in tracks.items():
        if trk['hits'] < 5:
            continue
        if trk.get('is_static', False) and not trk.get('confirmed_human', False):
            continue
        if trk['missed'] > 0:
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
        for line in lines_pattern:
            box_lines.append([line[0] + current_offset, line[1] + current_offset])
        c = [1.0, 0.5, 0.0]
        for _ in range(12):
            colors.append(c)
        current_offset += 8
    if not box_points:
        return None
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(np.vstack(box_points))
    line_set.lines = o3d.utility.Vector2iVector(np.array(box_lines).astype(np.int32))
    line_set.colors = o3d.utility.Vector3dVector(colors)
    return line_set

def list_frame_files(dirpath):
    files = glob.glob(os.path.join(dirpath, "* (Frame *).csv"))
    if not files:
        files = glob.glob(os.path.join(dirpath, "*.csv"))
    files.sort()
    return files

def load_bg_points(filename):
    try:
        import pandas as pd
        df = pd.read_csv(filename, usecols=['Point_X', 'Point_Y', 'Point_Z'])
        pts = df[['Point_X', 'Point_Y', 'Point_Z']].to_numpy(dtype=np.float64)
        return pts
    except Exception:
        data = np.genfromtxt(filename, delimiter=',', names=True, dtype=None, encoding='utf-8')
        pts = np.stack([data['Point_X'], data['Point_Y'], data['Point_Z']], axis=1).astype(np.float64)
        return pts

def clip_extremes(points, lower=1, upper=99):
    if points.size == 0:
        return points
    lo = np.percentile(points, lower, axis=0)
    hi = np.percentile(points, upper, axis=0)
    mask = (points[:, 0] >= lo[0]) & (points[:, 0] <= hi[0]) & \
           (points[:, 1] >= lo[1]) & (points[:, 1] <= hi[1]) & \
           (points[:, 2] >= lo[2]) & (points[:, 2] <= hi[2])
    return points[mask]

def compute_room_points(bg_points, fg_points, radius):
    if len(bg_points) == 0:
        return bg_points
    if len(fg_points) == 0:
        return bg_points
    p_bg = o3d.geometry.PointCloud()
    p_bg.points = o3d.utility.Vector3dVector(bg_points)
    p_fg = o3d.geometry.PointCloud()
    p_fg.points = o3d.utility.Vector3dVector(fg_points)
    d = np.asarray(p_bg.compute_point_cloud_distance(p_fg))
    keep = d > radius
    return np.asarray(p_bg.points)[keep]

def visualize_frames(frame_files, fps=10.0, lightness=0.5,
                     background_dir=None,
                     bg_radius_remove_fg=0.05,
                     bg_clip_percentile=99.0,
                     bg_outlier_radius=0.0,
                     bg_outlier_nb_points=0,
                     bg_max_points=100000,
                     bg_voxel_size=0.0,
                     bg_mode="per_frame",
                     bg_remove_per_frame=True,
                     show_ids=True,
                     show_track_bbox=True,
                     use_motion_bbox=False,
                     tracker_match_dist=1.0,
                     tracker_min_points=5,
                     tracker_min_hits=6,
                     tracker_max_age=30,
                     tracker_static_thresh=0.25,
                     fast_mode=False):
    if not frame_files:
        return

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="Clustered Frames")
    vis.get_render_option().background_color = np.asarray([0, 0, 0])
    vis.get_render_option().point_size = 1.0 # Match visualize_csv.py style
    
    pcd, labels = read_csv_to_pointcloud(frame_files[0], lightness=lightness)
    vis.add_geometry(pcd)

    pcd_bg = None
    bg_files = []
    bg_map = {}
    if background_dir and os.path.exists(background_dir):
        bg_files = list_frame_files(background_dir)
        bg_map = {os.path.basename(f): f for f in bg_files}

    def pick_bg_file(idx, cluster_path):
        b = bg_map.get(os.path.basename(cluster_path))
        if b:
            return b
        if idx < len(bg_files):
            return bg_files[idx]
        return None

    b0 = pick_bg_file(0, frame_files[0])
    if b0:
        bg_pts = load_bg_points(b0)
        if bg_clip_percentile > 0:
            bg_pts = clip_extremes(bg_pts, lower=1, upper=bg_clip_percentile)
        if bg_outlier_radius > 0 and bg_outlier_nb_points > 0 and len(bg_pts) > 0:
            tmp = o3d.geometry.PointCloud()
            tmp.points = o3d.utility.Vector3dVector(bg_pts)
            tmp, _ = tmp.remove_radius_outlier(nb_points=bg_outlier_nb_points, radius=bg_outlier_radius)
            bg_pts = np.asarray(tmp.points)
        if bg_voxel_size and bg_voxel_size > 0 and len(bg_pts) > 0:
            tmp = o3d.geometry.PointCloud()
            tmp.points = o3d.utility.Vector3dVector(bg_pts)
            tmp = tmp.voxel_down_sample(voxel_size=bg_voxel_size)
            bg_pts = np.asarray(tmp.points)
        fg_pts0 = np.asarray(pcd.points)
        if len(fg_pts0) > 0 and len(bg_pts) > 0:
            bg_pts = compute_room_points(bg_pts, fg_pts0, bg_radius_remove_fg)
        if len(bg_pts) > bg_max_points:
            idxs = np.random.choice(len(bg_pts), bg_max_points, replace=False)
            bg_pts = bg_pts[idxs]
        pcd_bg = o3d.geometry.PointCloud()
        pcd_bg.points = o3d.utility.Vector3dVector(bg_pts)
        if len(bg_pts) > 0:
            colors = np.empty((len(bg_pts), 3), dtype=np.float64)
            colors[:] = [0.7, 0.7, 0.7]
            pcd_bg.colors = o3d.utility.Vector3dVector(colors)
        vis.add_geometry(pcd_bg)
    
    # Initialize tracker
    # motion_threshold: Movement required to be considered "moving" (meters)
    # match_dist: Max distance to match objects between frames
    # min_points: Ignore small clusters (<10 points)
    tracker_motion = ObjectTracker(motion_threshold=0.20, match_dist=0.8, min_points=10)
    tracker = IndoorTracker(match_dist=tracker_match_dist,
                            min_points=tracker_min_points,
                            min_hits=tracker_min_hits,
                            max_age=tracker_max_age,
                            static_thresh=tracker_static_thresh)
    
    # Initialize first frame (no motion yet)
    curr_centroids = []
    curr_labels = []
    curr_counts = []
    unique_labels = np.unique(labels)
    for lbl in unique_labels:
        if lbl == -1: continue
        c_points = np.asarray(pcd.points)[labels == lbl]
        if len(c_points) > 0:
            curr_centroids.append(np.mean(c_points, axis=0))
            curr_labels.append(lbl)
            curr_counts.append(len(c_points))
            
    tracker_motion.update(curr_centroids, curr_labels, curr_counts)
            
    bbox_lineset = None
    track_bbox = None
    id_mesh = None
    
    for i, f in enumerate(frame_files[1:], start=1):
        # Check if window is closed
        if not vis.poll_events():
            break
            
        npcd, nlabels = read_csv_to_pointcloud(f, lightness=lightness)
        pcd.points = npcd.points
        pcd.colors = npcd.colors
        vis.update_geometry(pcd)

        if pcd_bg is not None and bg_mode == "per_frame":
            bf = pick_bg_file(i, f)
            if bf:
                bg_pts = load_bg_points(bf)
                if bg_clip_percentile > 0:
                    bg_pts = clip_extremes(bg_pts, lower=1, upper=bg_clip_percentile)
                if bg_outlier_radius > 0 and bg_outlier_nb_points > 0 and len(bg_pts) > 0:
                    tmp = o3d.geometry.PointCloud()
                    tmp.points = o3d.utility.Vector3dVector(bg_pts)
                    tmp, _ = tmp.remove_radius_outlier(nb_points=bg_outlier_nb_points, radius=bg_outlier_radius)
                    bg_pts = np.asarray(tmp.points)
                if bg_voxel_size and bg_voxel_size > 0 and len(bg_pts) > 0:
                    tmp = o3d.geometry.PointCloud()
                    tmp.points = o3d.utility.Vector3dVector(bg_pts)
                    tmp = tmp.voxel_down_sample(voxel_size=bg_voxel_size)
                    bg_pts = np.asarray(tmp.points)
                fg_pts = np.asarray(npcd.points)
                if bg_remove_per_frame and len(fg_pts) > 0 and len(bg_pts) > 0:
                    bg_pts = compute_room_points(bg_pts, fg_pts, bg_radius_remove_fg)
                if len(bg_pts) > bg_max_points:
                    idxs = np.random.choice(len(bg_pts), bg_max_points, replace=False)
                    bg_pts = bg_pts[idxs]
                pcd_bg.points = o3d.utility.Vector3dVector(bg_pts)
                if len(bg_pts) > 0:
                    colors = np.empty((len(bg_pts), 3), dtype=np.float64)
                    colors[:] = [0.7, 0.7, 0.7]
                    pcd_bg.colors = o3d.utility.Vector3dVector(colors)
                vis.update_geometry(pcd_bg)
        
        # Motion Detection Logic
        curr_centroids = []
        curr_labels = []
        curr_counts = []
        n_unique_labels = np.unique(nlabels)
        
        # Calculate centroids for current frame
        for lbl in n_unique_labels:
            if lbl == -1: continue
            c_points = np.asarray(npcd.points)[nlabels == lbl]
            if len(c_points) > 0:
                curr_centroids.append(np.mean(c_points, axis=0))
                curr_labels.append(lbl)
                curr_counts.append(len(c_points))
        
        # Update Tracker
        moving_labels = tracker_motion.update(curr_centroids, curr_labels, curr_counts)
        
        # Debug output to help tune thresholds
        if len(moving_labels) > 0:
             print(f"Frame {os.path.basename(f)}: {len(moving_labels)} moving objects detected.")

        # Update bounding boxes
        # Remove old one if it exists
        if bbox_lineset:
            vis.remove_geometry(bbox_lineset, reset_bounding_box=False)
            bbox_lineset = None
        if use_motion_bbox:
            new_bbox = get_cluster_bbox_lineset(np.asarray(npcd.points), nlabels, filter_labels=moving_labels)
            if new_bbox:
                vis.add_geometry(new_bbox, reset_bounding_box=False)
                bbox_lineset = new_bbox

        tracks = tracker.update(np.asarray(npcd.points), nlabels)
        if track_bbox:
            vis.remove_geometry(track_bbox, reset_bounding_box=False)
            track_bbox = None
        if id_mesh:
            vis.remove_geometry(id_mesh, reset_bounding_box=False)
            id_mesh = None
        if show_track_bbox:
            tb = get_tracker_bbox_lineset(tracks)
            if tb:
                vis.add_geometry(tb, reset_bounding_box=False)
                track_bbox = tb
        if show_ids:
            im = get_tracker_ids_mesh(tracks)
            if im:
                vis.add_geometry(im, reset_bounding_box=False)
                id_mesh = im
            
        vis.update_renderer()
        if fps > 0:
            time.sleep(max(0.0, 1.0 / fps))
            
    vis.destroy_window()

def main():
    parser = argparse.ArgumentParser(description="Visualize clustered CSV frames.")
    parser.add_argument("--dir", default=os.path.join(os.getcwd(), "7_clustered"), help="Directory containing clustered CSV frames.")
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--lightness", type=float, default=0.5, help="Lightness adjustment (0.0 to 1.0)")
    parser.add_argument("--background_dir", default=os.path.join(os.getcwd(), "7_filtered"), help="Directory containing background room CSV frames.")
    parser.add_argument("--bg_radius_remove_fg", type=float, default=0.05)
    parser.add_argument("--bg_clip_percentile", type=float, default=99.0)
    parser.add_argument("--bg_outlier_radius", type=float, default=0.0)
    parser.add_argument("--bg_outlier_nb_points", type=int, default=0)
    parser.add_argument("--bg_max_points", type=int, default=100000)
    parser.add_argument("--bg_voxel_size", type=float, default=0.0)
    parser.add_argument("--bg_mode", type=str, default="per_frame")
    parser.add_argument("--bg_remove_per_frame", type=lambda x: str(x).lower() in ["1","true","yes"], default=True)
    parser.add_argument("--show_ids", type=lambda x: str(x).lower() in ["1","true","yes"], default=True)
    parser.add_argument("--show_track_bbox", type=lambda x: str(x).lower() in ["1","true","yes"], default=True)
    parser.add_argument("--use_motion_bbox", type=lambda x: str(x).lower() in ["1","true","yes"], default=False)
    parser.add_argument("--tracker_match_dist", type=float, default=1.0)
    parser.add_argument("--tracker_min_points", type=int, default=5)
    parser.add_argument("--tracker_min_hits", type=int, default=6)
    parser.add_argument("--tracker_max_age", type=int, default=30)
    parser.add_argument("--tracker_static_thresh", type=float, default=0.25)
    parser.add_argument("--fast_mode", type=lambda x: str(x).lower() in ["1","true","yes"], default=False)
    
    args = parser.parse_args()
    
    if not os.path.exists(args.dir):
        print(f"Error: Directory '{args.dir}' does not exist. Please run generate_clustered_csv.py first.")
        return

    frame_files = list_frame_files(args.dir)
    if args.limit and args.limit > 0:
        frame_files = frame_files[:args.limit]
        
    print(f"Found {len(frame_files)} frames. Starting visualization...")
    if args.fast_mode:
        args.bg_max_points = min(args.bg_max_points, 30000)
        args.bg_outlier_radius = 0.0
        args.bg_outlier_nb_points = 0
        args.bg_voxel_size = max(args.bg_voxel_size, 0.05)
        args.bg_mode = "static"
        args.bg_remove_per_frame = False
        args.show_ids = False
        args.use_motion_bbox = False
    visualize_frames(frame_files,
                     fps=args.fps,
                     lightness=args.lightness,
                     background_dir=args.background_dir,
                     bg_radius_remove_fg=args.bg_radius_remove_fg,
                     bg_clip_percentile=args.bg_clip_percentile,
                     bg_outlier_radius=args.bg_outlier_radius,
                     bg_outlier_nb_points=args.bg_outlier_nb_points,
                     bg_max_points=args.bg_max_points,
                     bg_voxel_size=args.bg_voxel_size,
                     bg_mode=args.bg_mode,
                     bg_remove_per_frame=args.bg_remove_per_frame,
                     show_ids=args.show_ids,
                     show_track_bbox=args.show_track_bbox,
                     use_motion_bbox=args.use_motion_bbox,
                     tracker_match_dist=args.tracker_match_dist,
                     tracker_min_points=args.tracker_min_points,
                     tracker_min_hits=args.tracker_min_hits,
                     tracker_max_age=args.tracker_max_age,
                     tracker_static_thresh=args.tracker_static_thresh,
                     fast_mode=args.fast_mode)

if __name__ == "__main__":
    main()
