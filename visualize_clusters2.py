import numpy as np    
import glob    
import os    
import argparse    
import time    
import open3d as o3d    
import matplotlib.pyplot as plt    
from scipy.optimize import linear_sum_assignment    
from collections import deque    
    
class IndoorTracker:    
    """    
    [V4 抗抖动版] 引入轨迹效率分析，彻底压制静止物体的跳变误报。  
    """    
    def __init__(self,   
                 match_dist=1.0,      
                 min_points=5,        
                 min_hits=6,          
                 max_age=20,          # [User Request] 丢失20帧以上再放弃
                 static_thresh=0.25,
                 enable_kalman=True): # New Argument
            
        self.next_id = 0    
        self.match_dist = match_dist    
        self.min_points = min_points    
        self.min_hits = min_hits    
        self.max_age = max_age    
        self.static_thresh = static_thresh
        self.enable_kalman = enable_kalman
    
        # 平滑参数    
        self.alpha_pos_move = 0.5       
        self.alpha_dim_move = 0.05   
            
        self.alpha_pos_static = 0.05   
        self.alpha_dim_static = 0.01   
            
        self.tracks = {}     
        self.kf_Q = 0.1
        self.kf_R = 1.0
        self.metrics = {'created': 0, 'matched': 0, 'removed': 0}
    
    def update(self, points, labels, frame_idx=None):    
        unique_labels = np.unique(labels)    
        measurements = []    
            
        for lbl in unique_labels:    
            if lbl == -1: continue    
            mask = (labels == lbl)    
            c_points = points[mask]    
            if len(c_points) < self.min_points: continue    
            
            # [新增] 二次聚类：检查该Label是否包含多个分离的物体  
            sub_pcd = o3d.geometry.PointCloud()  
            sub_pcd.points = o3d.utility.Vector3dVector(c_points)  
            sub_labels = np.array(sub_pcd.cluster_dbscan(eps=0.4, min_points=10, print_progress=False))  
            if len(sub_labels) == 0: continue  
              
            sub_unique = np.unique(sub_labels)  
            sub_clusters = []
            for sub_lbl in sub_unique:
                if sub_lbl == -1: continue
                sub_mask = (sub_labels == sub_lbl)
                sub_points = c_points[sub_mask]
                if len(sub_points) < self.min_points: continue
                centroid = np.mean(sub_points, axis=0)
                sub_clusters.append({'points': sub_points, 'centroid': centroid})

            final_clusters = []
            centroid_threshold = 0.8
            for i in range(len(sub_clusters)):
                merged = False
                for j in range(i+1, len(sub_clusters)):
                    d = np.linalg.norm(sub_clusters[i]['centroid'] - sub_clusters[j]['centroid'])
                    if d < centroid_threshold:
                        merged_points = np.vstack([sub_clusters[i]['points'], sub_clusters[j]['points']])
                        final_clusters.append(merged_points)
                        merged = True
                        break
                if not merged:
                    final_clusters.append(sub_clusters[i]['points'])

            for pts in final_clusters:
                if len(pts) < self.min_points: continue
                mn = np.min(pts, axis=0)
                mx = np.max(pts, axis=0)
                measurements.append({'pos': (mn+mx)/2.0, 'dims': mx-mn, 'label': lbl})    
    
        # 关联匹配 (匈牙利算法)  
        track_ids = list(self.tracks.keys())    
        assigned_tracks = set()    
        assigned_meas = set()    
            
        if len(track_ids) > 0 and len(measurements) > 0:    
            # 1. 位置矩阵
            t_pos = np.array([self.tracks[tid]['pos'] for tid in track_ids])   
            m_pos = np.array([m['pos'] for m in measurements])    
            diff_pos = t_pos[:, None, :] - m_pos[None, :, :]    
            dist_pos = np.linalg.norm(diff_pos, axis=2)    
            
            # 2. 尺寸矩阵
            t_dims = np.array([self.tracks[tid]['dims'] for tid in track_ids])
            m_dims = np.array([m['dims'] for m in measurements])
            diff_dims = t_dims[:, None, :] - m_dims[None, :, :]
            dist_dims = np.linalg.norm(diff_dims, axis=2)
            
            # 3. 综合代价矩阵
            cost_matrix = dist_pos + 0.5 * dist_dims
            for r, tid in enumerate(track_ids):
                if self.tracks[tid].get('confidence', 0.0) > 0.5:
                    cost_matrix[r, :] *= 0.8
            
            row_ind, col_ind = linear_sum_assignment(cost_matrix)    
                
            for r, c in zip(row_ind, col_ind):    
                if dist_pos[r, c] < 2.0 and dist_dims[r, c] < 1.2:    
                    tid = track_ids[r]    
                    self.update_track_adaptive(tid, measurements[c], frame_idx=frame_idx)    
                    assigned_tracks.add(tid)    
                    assigned_meas.add(c)    
                    self.metrics['matched'] += 1    
    
        # 新增追踪    
        for m_idx, meas in enumerate(measurements):    
            if m_idx not in assigned_meas:    
                self.create_track(meas)    
                self.metrics['created'] += 1    
                    
        # 删除丢失    
        to_remove = []    
        for tid in self.tracks:    
            if tid not in assigned_tracks:    
                trk = self.tracks[tid]    
                trk['missed'] += 1    
                
                # Predict Position for missed tracks
                if not trk['is_static']:    
                    if self.enable_kalman and trk.get('pred_pos') is not None:
                         # Smooth transition to prediction
                         trk['pos'] = trk['pred_pos']
                    else:
                         trk['pos'] += trk['velocity']
                
                trk['confidence'] = max(0.0, trk.get('confidence', 0.0) - 0.1)
                
                if trk['missed'] > self.max_age:    
                    to_remove.append(tid)    
            
        for tid in to_remove:    
            del self.tracks[tid]    
            self.metrics['removed'] += 1    
                
        return self.tracks    
    
    def get_report(self):
        m = self.metrics.copy()
        tp = m.get('matched', 0)
        fp = max(0, m.get('created', 0) - tp)
        fn = m.get('removed', 0)
        mota = None
        if tp + fn + fp > 0:
            mota = max(0.0, 1.0 - float(fn + fp) / float(tp + fn + fp))
        m['mota'] = mota
        return m
    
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
            'state_counter': 0,
            'confidence': 0.0,
            'frame_idx': 0,
            'physical_velocity': np.zeros(3),
            'acceleration': np.zeros(3),
            'kf_state': np.array([meas['pos'][0], meas['pos'][1], meas['pos'][2], 0.0, 0.0, 0.0], dtype=np.float64),
            'kf_P': np.eye(6, dtype=np.float64),
            'pred_horizon': 3,
            'pred_pos': None
        }    
        self.next_id += 1    
  
    def update_track_adaptive(self, tid, meas, frame_idx=None):    
        track = self.tracks[tid]    
        old_pos = track['pos'].copy()    
        old_vel = track.get('physical_velocity', np.zeros(3)).copy()
          
        track['history'].append(meas['pos'][:2])  
        
        # --- 核心改进：基于轨迹效率的运动判定 ---  
        is_moving_signal = False  
        dist_from_anchor = np.linalg.norm(meas['pos'][:2] - track['anchor_pos'][:2])  
        
        if len(track['history']) >= 5:  
            hist_arr = np.array(track['history'])  
            steps = np.linalg.norm(np.diff(hist_arr, axis=0), axis=1)  
            total_path = np.sum(steps)  
            net_disp = np.linalg.norm(hist_arr[-1] - hist_arr[0])  
            efficiency = net_disp / total_path if total_path > 0 else 0
            if (dist_from_anchor > 0.25 and efficiency > 0.7) or \
               (dist_from_anchor > 0.6 and efficiency > 0.3):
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
            
        if self.enable_kalman and frame_idx is not None:
            dt = max(0.0001, (frame_idx - track.get('frame_idx', 0)) * 0.1)
            F = np.eye(6)
            F[0,3] = dt; F[1,4] = dt; F[2,5] = dt
            Q = np.eye(6) * self.kf_Q
            z = np.array([meas['pos'][0], meas['pos'][1], meas['pos'][2]], dtype=np.float64)
            H = np.zeros((3,6)); H[0,0] = 1.0; H[1,1] = 1.0; H[2,2] = 1.0
            R = np.eye(3) * self.kf_R
            x_pred = F @ track['kf_state']
            P_pred = F @ track['kf_P'] @ F.T + Q
            y = z - H @ x_pred
            S = H @ P_pred @ H.T + R
            K = P_pred @ H.T @ np.linalg.inv(S)
            x_upd = x_pred + K @ y
            P_upd = (np.eye(6) - K @ H) @ P_pred
            track['kf_state'] = x_upd
            track['kf_P'] = P_upd
            track['physical_velocity'] = (track['pos'] - old_pos) / dt
            track['acceleration'] = (track['physical_velocity'] - old_vel) / dt
            track['frame_idx'] = frame_idx
            ph = int(track.get('pred_horizon', 3))
            xh = x_upd.copy()
            for _ in range(ph):
                xh = F @ xh
            track['pred_pos'] = xh[:3]
        
        track['hits'] += 1    
        track['missed'] = 0    
        track['label'] = meas['label']    
        track['confidence'] = min(1.0, track.get('confidence', 0.0) + 0.2)
    
def get_tracker_ids_mesh(tracks):
    combined_mesh = o3d.geometry.TriangleMesh()
    has_text = False
    try:
        if not hasattr(o3d.t.geometry.TriangleMesh, 'create_text'):
            return None
    except:
        return None
    scale_height = 0.4
    for tid, trk in tracks.items():
        if trk['hits'] < 5: continue
        # Allow showing IDs for missed tracks if they are confirmed humans
        if trk['missed'] > 0 and not trk.get('confirmed_human', False): continue
        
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
                mesh.scale(scale_factor, center=(0,0,0))
            mesh.paint_uniform_color([0.0, 1.0, 1.0])
            R = mesh.get_rotation_matrix_from_xyz((-np.pi/6, 0, 0))
            mesh.rotate(R, center=(0,0,0))
            center = mesh.get_center()
            mesh.translate(-center)
            target_pos = np.array([cx, cy, cz + dz/2.0 + 0.3])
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
        if trk['hits'] < 5: continue    
        
        # Static check
        if trk.get('is_static', False) and not trk.get('confirmed_human', False):  
            continue  
          
        # Missed Logic: Allow showing if missed <= max_age
        # But maybe change color to indicate prediction?
        is_missed = trk['missed'] > 0
        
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
                
        # Color: Orange for normal, Gray/Blue for missed/prediction
        if is_missed:
            c = [0.5, 0.5, 0.5] # Gray for prediction
        else:
            c = [1.0, 0.5, 0.0] # Orange for tracking
                
        for _ in range(12): colors.append(c)    
        current_offset += 8    
            
    if not box_points: return None    
        
    line_set = o3d.geometry.LineSet()    
    line_set.points = o3d.utility.Vector3dVector(np.vstack(box_points))    
    line_set.lines = o3d.utility.Vector2iVector(np.array(box_lines).astype(np.int32))    
    line_set.colors = o3d.utility.Vector3dVector(colors)    
    return line_set    
  
# ... (Load, Read, Main functions remain same as before) ...  
def load_points_and_cluster(filename):    
    try:    
        import pandas as pd    
        df = pd.read_csv(filename, usecols=['Point_X', 'Point_Y', 'Point_Z', 'cluster'])    
        points = df[['Point_X', 'Point_Y', 'Point_Z']].to_numpy(dtype=np.float64)    
        cluster = df['cluster'].to_numpy(dtype=np.int32)    
        return points, cluster
    except Exception:
        pass
    # Fallback to csv module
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
                    x = float(row[idx_x])
                    y = float(row[idx_y])
                    z = float(row[idx_z])
                    if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(z)):
                        continue
                    pts.append((x, y, z))
                    if idx_c is not None:
                        c = int(float(row[idx_c]))
                    else:
                        c = 0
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
    unique_labels = np.unique(labels)    
    colors = np.zeros((len(labels), 3))    
    noise_mask = (labels == -1)    
    colors[noise_mask] = [0.2, 0.2, 0.2]     
    cluster_mask = ~noise_mask    
    if np.any(cluster_mask):    
        cluster_labels = labels[cluster_mask]    
        cmap = plt.get_cmap("tab20")    
        normalized_labels = (cluster_labels % 20) / 19.0     
        mapped_colors = cmap(normalized_labels)[:, :3]    
        colors[cluster_mask] = mapped_colors    
    if lightness > 0:    
        colors[noise_mask] = colors[noise_mask] * (1 - lightness) + lightness    
    return colors    
    
def read_csv_to_pointcloud(filename, lightness=0.5):    
    points, labels = load_points_and_cluster(filename)    
    colors = make_cluster_colors(labels, lightness=lightness)    
    pcd = o3d.geometry.PointCloud()    
    pcd.points = o3d.utility.Vector3dVector(points)    
    pcd.colors = o3d.utility.Vector3dVector(colors)    
    return pcd, labels    
    
def list_frame_files(dirpath):    
    pattern = os.path.join(dirpath, "* (Frame *).csv")    
    files = glob.glob(pattern)    
    if not files:
        files = glob.glob(os.path.join(dirpath, "*.csv"))
    files.sort()    
    return files    
    
def visualize_frames(frame_files, fps=10.0, lightness=0.5):    
    if not frame_files: return    

    # Pre-calculate global bounds (simplified)
    print("Calculating global bounds...")
    all_points_sample = []
    step = max(1, len(frame_files) // 20)
    for i in range(0, len(frame_files), step):
        pts, _ = load_points_and_cluster(frame_files[i])
        if len(pts) > 0:
            if len(pts) > 1000:
                idx = np.random.choice(len(pts), 1000, replace=False)
                pts = pts[idx]
            all_points_sample.append(pts)
    
    global_center = np.zeros(3)
    min_bound = np.zeros(3)
    max_bound = np.zeros(3)
    has_bounds = False

    if all_points_sample:
        global_pts = np.vstack(all_points_sample)
        if len(global_pts) > 0:
            min_bound = np.percentile(global_pts, 1, axis=0)
            max_bound = np.percentile(global_pts, 99, axis=0)
            global_center = np.median(global_pts, axis=0)
            has_bounds = True
    
    vis = o3d.visualization.Visualizer()    
    vis.create_window(window_name="Indoor Object Tracking")    
    vis.get_render_option().background_color = np.asarray([0, 0, 0])    
    vis.get_render_option().point_size = 2.0    
        
    pcd, labels = read_csv_to_pointcloud(frame_files[0], lightness=lightness)    
    vis.add_geometry(pcd)    

    if has_bounds:
        view_ctl = vis.get_view_control()
        view_ctl.set_lookat(global_center)
        dummy = o3d.geometry.PointCloud()
        dummy.points = o3d.utility.Vector3dVector(np.vstack([min_bound, max_bound]))
        vis.add_geometry(dummy)
        vis.reset_view_point(True)
        vis.remove_geometry(dummy, reset_bounding_box=False)
        view_ctl.set_zoom(0.6)
        print("View aligned to global bounds.")
        
    tracker = IndoorTracker()    
    bbox_lineset = None    
    ids_lineset = None 
        
    for f in frame_files:    
        if not vis.poll_events(): break    
                
        npcd, nlabels = read_csv_to_pointcloud(f, lightness=lightness)    
        points = np.asarray(npcd.points)    
            
        tracker.update(points, nlabels)    
            
        pcd.points = npcd.points    
        pcd.colors = npcd.colors    
        vis.update_geometry(pcd)    
            
        if bbox_lineset: vis.remove_geometry(bbox_lineset, reset_bounding_box=False)    
        bbox_lineset = get_tracker_bbox_lineset(tracker.tracks)    
        if bbox_lineset: vis.add_geometry(bbox_lineset, reset_bounding_box=False)    
        
        if ids_lineset: vis.remove_geometry(ids_lineset, reset_bounding_box=False)
        ids_lineset = get_tracker_ids_mesh(tracker.tracks)
        if ids_lineset: vis.add_geometry(ids_lineset, reset_bounding_box=False)
                
        vis.update_renderer()    
        if fps > 0: time.sleep(1.0 / fps)    
                
    vis.destroy_window()    
    
def main():    
    parser = argparse.ArgumentParser(description="Visualize clustered CSV frames.")    
    parser.add_argument("--dir", default=os.path.join(os.getcwd(), "7_clustered"), help="Directory containing clustered CSV frames.")    
    parser.add_argument("--fps", type=float, default=10.0)    
    parser.add_argument("--limit", type=int, default=0)    
    parser.add_argument("--lightness", type=float, default=0.5)    
        
    args = parser.parse_args()    
    if not os.path.exists(args.dir):    
        print(f"Error: Directory '{args.dir}' does not exist.")    
        return    
    frame_files = list_frame_files(args.dir)    
    if args.limit and args.limit > 0:    
        frame_files = frame_files[:args.limit]    
    print(f"Found {len(frame_files)} frames.")    
    visualize_frames(frame_files, fps=args.fps, lightness=args.lightness)    
    
if __name__ == "__main__":    
    main()    
