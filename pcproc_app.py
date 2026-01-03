import os
import glob
import argparse
import numpy as np
import pandas as pd
from pcproc.config import default_config, load_config, save_config
from pcproc.pipeline import Pipeline
from pcproc.logger import CsvLogger, AlertsLogger
from visualize_clusters2 import IndoorTracker
from read_csv import make_colors
import open3d as o3d
import time
import matplotlib.pyplot as plt

def list_frame_files(dirpath):
    files = glob.glob(os.path.join(dirpath, "* (Frame *).csv"))
    if not files:
        files = glob.glob(os.path.join(dirpath, "*.csv"))
    files.sort()
    return files

def load_points_with_intensity(path):
    try:
        df = pd.read_csv(path)
        pts = df[['Point_X','Point_Y','Point_Z']].to_numpy(dtype=np.float64)
        inten = df['intensity'].to_numpy(dtype=np.float64) if 'intensity' in df.columns else np.ones(len(pts), dtype=np.float64)
        return pts, inten
    except Exception:
        return np.empty((0,3), dtype=np.float64), np.empty((0,), dtype=np.float64)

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

def main():
    parser = argparse.ArgumentParser(description="Integrated point cloud processor")
    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--work_dir", type=str, default=None)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--save_config", type=str, default=None)
    parser.add_argument("--resume", type=lambda x: str(x).lower() in ["1","true","yes"], default=False)
    parser.add_argument("--visualize", type=lambda x: str(x).lower() in ["1","true","yes"], default=False)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--point_size", type=float, default=2.0)
    parser.add_argument("--roi", type=str, default=None)
    parser.add_argument("--enable_sor", type=lambda x: str(x).lower() in ["1","true","yes"], default=None)
    parser.add_argument("--enable_walls", type=lambda x: str(x).lower() in ["1","true","yes"], default=None)
    parser.add_argument("--enable_ground", type=lambda x: str(x).lower() in ["1","true","yes"], default=None)
    # Removed remove_table argument
    parser.add_argument("--cluster_eps", type=float, default=None)
    parser.add_argument("--cluster_min_points", type=int, default=None)
    parser.add_argument("--cluster_voxel_size", type=float, default=None)
    parser.add_argument("--enable_voxel_filter", type=lambda x: str(x).lower() in ["1","true","yes"], default=True)
    parser.add_argument("--enable_roi_filter", type=lambda x: str(x).lower() in ["1","true","yes"], default=False)
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--end_index", type=int, default=0)
    parser.add_argument("--segment_roi", type=str, default=None)
    parser.add_argument("--fall_drop_ratio", type=float, default=0.5)
    parser.add_argument("--fall_window_frames", type=int, default=10)
    parser.add_argument("--fall_duration_frames", type=int, default=10)
    parser.add_argument("--loiter_static_frames", type=int, default=50)
    parser.add_argument("--chase_speed_threshold", type=float, default=1.5)
    parser.add_argument("--chase_distance_delta", type=float, default=0.3)
    parser.add_argument("--chase_consecutive_frames", type=int, default=3)
    parser.add_argument("--fight_proximity_range", type=float, default=2.0)
    parser.add_argument("--fight_speed_var_sum", type=float, default=1.5)
    parser.add_argument("--fight_window_frames", type=int, default=5)
    parser.add_argument("--min_height", type=float, default=0.0)
    parser.add_argument("--max_height", type=float, default=10.0)
    parser.add_argument("--min_speed", type=float, default=0.0)
    parser.add_argument("--max_speed", type=float, default=100.0)
    
    # New Arguments
    parser.add_argument("--radar_inverted", type=lambda x: str(x).lower() in ["1","true","yes"], default=False)
    parser.add_argument("--show_background", type=lambda x: str(x).lower() in ["1","true","yes"], default=False)
    parser.add_argument("--cluster_method", type=str, default='dbscan', help="dbscan or hdbscan")
    parser.add_argument("--enable_kalman", type=lambda x: str(x).lower() in ["1","true","yes"], default=True)
    parser.add_argument("--viz_mode", type=int, default=5, help="1:Raw, 2:Filtered, 3:NoBG, 4:Clustered, 5:Final")
    
    args = parser.parse_args()
    
    cfg = default_config()
    if args.config and os.path.exists(args.config):
        cfg = load_config(args.config)
    
    # Improved ROI Parsing
    if args.roi and args.enable_roi_filter:
        try:
            # Handle both comma and space separators
            import re
            parts_str = re.split(r'[,\s]+', args.roi.strip())
            # Remove empty strings from split
            parts = [float(x) for x in parts_str if x]
            
            if len(parts) == 6:
                # Auto-sort bounds to ensure min < max
                x_b = sorted((parts[0], parts[1]))
                y_b = sorted((parts[2], parts[3]))
                z_b = sorted((parts[4], parts[5]))
                
                cfg.setdefault('filters', {})['roi'] = {
                    'x': (x_b[0], x_b[1]), 
                    'y': (y_b[0], y_b[1]), 
                    'z': (z_b[0], z_b[1])
                }
                print(f"[App] ROI Filter Configured: X={x_b}, Y={y_b}, Z={z_b}")
            else:
                print(f"[App] Warning: ROI string '{args.roi}' parsed into {len(parts)} parts. Expected 6.")
        except Exception as e:
            print(f"[App] Error parsing ROI: {e}")
            pass
    elif not args.enable_roi_filter:
        if 'filters' in cfg and 'roi' in cfg['filters']:
            del cfg['filters']['roi']

    if args.enable_sor is not None:
        cfg.setdefault('filters', {})['enable_sor'] = bool(args.enable_sor)
    if args.enable_walls is not None:
        cfg['enable_walls'] = bool(args.enable_walls)
    if args.enable_ground is not None:
        cfg['enable_ground'] = bool(args.enable_ground)
    # Removed remove_table logic
    if args.cluster_eps is not None:
        cfg.setdefault('cluster', {})['eps'] = float(args.cluster_eps)
    if args.cluster_min_points is not None:
        cfg.setdefault('cluster', {})['min_points'] = int(args.cluster_min_points)
    if args.cluster_voxel_size is not None:
        cfg.setdefault('cluster', {})['voxel_size'] = float(args.cluster_voxel_size)
    if args.enable_voxel_filter is not None:
        if not args.enable_voxel_filter:
            cfg.setdefault('cluster', {})['voxel_size'] = 0.0 # 0.0 means disabled
    
    # Pass hints to cfg
    cfg['radar_inverted'] = args.radar_inverted
    cfg.setdefault('cluster', {})['method'] = args.cluster_method
    
    if args.save_config:
        save_config(cfg, args.save_config)
    files = list_frame_files(args.input_dir)
    if not files:
        print("no input files")
        return
    work_dir = args.work_dir or os.path.join(args.input_dir, ".pcproc")
    os.makedirs(work_dir, exist_ok=True)
    ckpt_path = os.path.join(work_dir, "checkpoint.json")
    start_idx = 0
    if args.resume and os.path.exists(ckpt_path):
        try:
            import json
            with open(ckpt_path, "r", encoding="utf-8") as fr:
                ckpt = json.load(fr)
                start_idx = int(ckpt.get("last_idx", 0))
        except Exception:
            start_idx = 0
    pipe = Pipeline(cfg)
    # frame range segmentation
    if args.end_index and args.end_index > 0:
        files = files[max(0, args.start_index):min(len(files), args.end_index)]
    else:
        files = files[max(0, args.start_index):]

    # optional track-space segmentation ROI
    seg_roi = None
    if args.segment_roi:
        try:
            parts = [float(x) for x in args.segment_roi.split(',')]
            if len(parts) == 6:
                seg_roi = {'x': (parts[0], parts[1]), 'y': (parts[2], parts[3]), 'z': (parts[4], parts[5])}
        except Exception:
            seg_roi = None

    # Initialize Loggers
    # We want timings in both modes
    timings_logger = CsvLogger(work_dir)
    alerts = AlertsLogger(work_dir)

    if args.visualize:
        vis = o3d.visualization.VisualizerWithKeyCallback()
        vis.create_window(window_name="PcProc Pipeline", width=1280, height=720)
        vis.get_render_option().background_color = np.asarray([0, 0, 0])
        vis.get_render_option().point_size = args.point_size
        
        # Pause Control
        is_paused = False
        def toggle_pause(vis):
            nonlocal is_paused
            is_paused = not is_paused
            print(f"Paused: {is_paused}")
            return False
        
        vis.register_key_callback(ord(" "), toggle_pause)
        
        pcd = o3d.geometry.PointCloud()
        # Initialize with a dummy point to prevent warnings if first frame is empty
        pcd.points = o3d.utility.Vector3dVector(np.array([[0,0,0]], dtype=np.float64))
        vis.add_geometry(pcd)
        
        # --- ROI Box Visualization ---
        roi_box_ls = None
        if 'filters' in cfg and 'roi' in cfg['filters']:
            r = cfg['filters']['roi']
            # We assume sorted bounds now
            min_b = np.array([r['x'][0], r['y'][0], r['z'][0]])
            max_b = np.array([r['x'][1], r['y'][1], r['z'][1]])
            
            # Create corners
            corners = np.array([
                [min_b[0], min_b[1], min_b[2]], [max_b[0], min_b[1], min_b[2]],
                [max_b[0], max_b[1], min_b[2]], [min_b[0], max_b[1], min_b[2]],
                [min_b[0], min_b[1], max_b[2]], [max_b[0], min_b[1], max_b[2]],
                [max_b[0], max_b[1], max_b[2]], [min_b[0], max_b[1], max_b[2]]
            ])
            lines = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]]
            colors = [[1, 0, 0] for _ in range(len(lines))] # Red box for ROI
            
            roi_box_ls = o3d.geometry.LineSet()
            roi_box_ls.points = o3d.utility.Vector3dVector(corners)
            roi_box_ls.lines = o3d.utility.Vector2iVector(lines)
            roi_box_ls.colors = o3d.utility.Vector3dVector(colors)
            vis.add_geometry(roi_box_ls)
            print("[App] Added ROI visualization box.")

        # View Control Flag
        reset_view = True
        
        tracker = IndoorTracker(max_age=20, enable_kalman=args.enable_kalman) # Updated max_age and KF
        bbox_ls = None
        room_box_ls = None
        fall_hist = {}
        static_count = {}
        pair_dist_hist = {}
        speed_hist = {}
        
        print(f"Starting visualization loop with {len(files)} frames...")
        print("Press SPACE to Pause/Resume.")
        
        i = 0
        while i < len(files):
            if not vis.poll_events():
                break
            
            if is_paused:
                time.sleep(0.05)
                continue
                
            f = files[i]
            print(f"Processing frame {start_idx + i}/{len(files) + start_idx}: {os.path.basename(f)}")
            pts, inten = load_points_with_intensity(f)
            
            # Use return_stages for flexibility
            stages = pipe.process_frame(pts, inten, return_stages=True)
            
            # Select Visualization Data based on Mode
            viz_mode = args.viz_mode
            
            display_pts = np.empty((0,3))
            display_colors = np.empty((0,3))
            
            if viz_mode == 1: # Raw
                display_pts = stages['raw']
                if len(inten) == len(display_pts):
                     display_colors = make_colors(inten, cmap_name='jet', lightness=0)
                else:
                     display_colors = np.ones((len(display_pts), 3)) * [1.0, 0.0, 0.0] # Red fallback
            elif viz_mode == 2: # Filtered
                display_pts = stages['filtered']
                display_colors = np.ones((len(display_pts), 3)) * [0.0, 1.0, 0.0] # Green
            elif viz_mode == 3: # No Background
                display_pts = stages['no_bg']
                display_colors = np.ones((len(display_pts), 3)) * [0.0, 1.0, 1.0] # Cyan
            elif viz_mode >= 4: # Clustered / Final
                pts_cl, labels = stages['clustered']
                display_pts = pts_cl
                # Explicitly ignore intensity, use cluster colors
                display_colors = make_cluster_colors(labels)
            
            # Log timings (if valid frame processed)
            if pipe.last_timings:
                timings_logger.write(start_idx + i, pipe.last_timings)

            # Update Room Box Visualization if calibrated
            if room_box_ls is None and pipe.room_filter.is_calibrated:
                rb = pipe.room_filter.get_room_box()
                if rb is not None:
                    # Create wireframe box from corners (OBB supported)
                    # rb is 8 corners [8x3]
                    
                    # Define lines for 8 corners (standard box order)
                    # 0-1, 1-2, 2-3, 3-0 (bottom)
                    # 4-5, 5-6, 6-7, 7-4 (top)
                    # 0-4, 1-5, 2-6, 3-7 (sides)
                    lines = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]]
                    colors = [[0,1,0] for _ in range(len(lines))] # Green box
                    room_box_ls = o3d.geometry.LineSet()
                    room_box_ls.points = o3d.utility.Vector3dVector(rb)
                    room_box_ls.lines = o3d.utility.Vector2iVector(lines)
                    room_box_ls.colors = o3d.utility.Vector3dVector(colors)
                    vis.add_geometry(room_box_ls)

            # Update Point Cloud
            if len(display_pts) > 0:
                pcd.points = o3d.utility.Vector3dVector(display_pts)
                pcd.colors = o3d.utility.Vector3dVector(display_colors)
                
                # Auto-center camera on first valid frame (skipped first 5 frames)
                if reset_view and len(display_pts) > 10: # Ensure we have some points
                    vis.reset_view_point(True)
                    reset_view = False
            else:
                pcd.points = o3d.utility.Vector3dVector(np.zeros((0,3), dtype=np.float64))
                pcd.colors = o3d.utility.Vector3dVector(np.zeros((0,3), dtype=np.float64))
                
            # Mode 5: Final (Tracking + Alerts)
            if viz_mode == 5:
                pts_cl, labels = stages['clustered'] # Use clustered data for tracking
                tracks = tracker.update(pts_cl, labels, frame_idx=start_idx + i)
                events = {}
                for tid, trk in tracks.items():
                    h = fall_hist.get(tid)
                    if h is None:
                        h = {'z': [], 't': []}
                        fall_hist[tid] = h
                    h['z'].append(float(trk['dims'][2]))
                    h['t'].append(start_idx + i)
                    if len(h['z']) > max(20, args.fall_window_frames):
                        h['z'].pop(0); h['t'].pop(0)
                    if len(h['z']) >= args.fall_window_frames:
                        z0 = h['z'][0]
                        z_now = h['z'][-1]
                        drop_ratio = args.fall_drop_ratio
                        if z0 > 0 and (z_now <= drop_ratio * z0):
                            if (h['t'][-1] - h['t'][0]) >= args.fall_duration_frames:
                                events[tid] = 'fall'
                                print(f"fall tid={tid} frame={start_idx+i} z0={z0:.2f} z={z_now:.2f}")
                                alerts.write(start_idx+i, 'fall', tid, trk['pos'], f"z0={z0:.2f},z={z_now:.2f}")
                    sc = static_count.get(tid, 0)
                    if trk.get('is_static', False):
                        sc += 1
                    else:
                        sc = 0
                    static_count[tid] = sc
                    if sc >= args.loiter_static_frames:
                        events[tid] = 'loiter'
                        print(f"loiter tid={tid} frame={start_idx+i} static_frames={sc}")
                        alerts.write(start_idx+i, 'loiter', tid, trk['pos'], f"static_frames={sc}")
                    sh = speed_hist.get(tid)
                    if sh is None:
                        sh = []
                        speed_hist[tid] = sh
                    sp = float(np.linalg.norm(trk.get('physical_velocity', np.zeros(3))))
                    sh.append(sp)
                    if len(sh) > 5:
                        sh.pop(0)
                    # attribute filters
                    hgt = float(trk['dims'][2])
                    if not (args.min_height <= hgt <= args.max_height):
                        events.pop(tid, None)
                    if not (args.min_speed <= sp <= args.max_speed):
                        events.pop(tid, None)
                    if seg_roi is not None:
                        cx, cy, cz = trk['pos']
                        if not ((cx >= seg_roi['x'][0] and cx <= seg_roi['x'][1]) and (cy >= seg_roi['y'][0] and cy <= seg_roi['y'][1]) and (cz >= seg_roi['z'][0] and cz <= seg_roi['z'][1])):
                            events.pop(tid, None)
                tids = list(tracks.keys())
                for a in range(len(tids)):
                    for b in range(a+1, len(tids)):
                        ta = tracks[tids[a]]; tb = tracks[tids[b]]
                        da = float(np.linalg.norm(ta['pos'] - tb['pos']))
                        key = (tids[a], tids[b])
                        hist = pair_dist_hist.get(key)
                        if hist is None:
                            hist = []
                            pair_dist_hist[key] = hist
                        hist.append(da)
                        if len(hist) > max(4, args.chase_consecutive_frames):
                            hist.pop(0)
                        va = float(np.linalg.norm(ta.get('physical_velocity', np.zeros(3))))
                        vb = float(np.linalg.norm(tb.get('physical_velocity', np.zeros(3))))
                        if va > args.chase_speed_threshold and vb > args.chase_speed_threshold and len(hist) >= args.chase_consecutive_frames:
                            deltas = [hist[-k] - hist[-k-1] for k in range(1, args.chase_consecutive_frames+1)]
                            if all(d < -args.chase_distance_delta for d in deltas):
                                events[tids[a]] = 'chase'; events[tids[b]] = 'chase'
                                print(f"chase tid={tids[a]},{tids[b]} frame={start_idx+i} d={hist[-1]:.2f}")
                                alerts.write(start_idx+i, 'chase', f"{tids[a]},{tids[b]}", (ta['pos']+tb['pos'])/2.0, f"dist={hist[-1]:.2f}")
                        close = da <= args.fight_proximity_range
                        if close:
                            sa = speed_hist.get(tids[a], [])
                            sb = speed_hist.get(tids[b], [])
                            if len(sa) >= args.fight_window_frames and len(sb) >= args.fight_window_frames:
                                va_var = float(np.std(sa))
                                vb_var = float(np.std(sb))
                                if (va_var + vb_var) > args.fight_speed_var_sum:
                                    events[tids[a]] = 'fight'; events[tids[b]] = 'fight'
                                    print(f"fight tid={tids[a]},{tids[b]} frame={start_idx+i} var={va_var+vb_var:.2f}")
                                    alerts.write(start_idx+i, 'fight', f"{tids[a]},{tids[b]}", (ta['pos']+tb['pos'])/2.0, f"var={va_var+vb_var:.2f}")
                if bbox_ls:
                    vis.remove_geometry(bbox_ls, reset_bounding_box=False)
                    bbox_ls = None
                box_points = []
                box_lines = []
                box_colors = []
                pattern = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]]
                offset = 0
                for tid, trk in tracks.items():
                    if trk['hits'] < 5: continue
                    # Update: Allow missed tracks if confirmed human
                    if trk['missed'] > 0 and not trk.get('confirmed_human', False): continue
                    
                    cx, cy, cz = trk['pos']
                    dx, dy, dz = trk['dims']/2.0
                    corners = np.array([[cx-dx,cy-dy,cz-dz],[cx+dx,cy-dy,cz-dz],[cx+dx,cy+dy,cz-dz],[cx-dx,cy+dy,cz-dz],[cx-dx,cy-dy,cz+dz],[cx+dx,cy-dy,cz+dz],[cx+dx,cy+dy,cz+dz],[cx-dx,cy+dy,cz+dz]], dtype=np.float64)
                    box_points.append(corners)
                    for ln in pattern:
                        box_lines.append([ln[0] + offset, ln[1] + offset])
                    
                    is_missed = trk['missed'] > 0
                    if is_missed:
                        col = [0.5, 0.5, 0.5] # Prediction color
                    else:
                        col = [1.0, 0.5, 0.0]
                        ev = events.get(tid)
                        if ev == 'fall': col = [1.0, 0.0, 0.0]
                        elif ev == 'loiter': col = [1.0, 1.0, 0.0]
                        elif ev == 'chase': col = [0.0, 1.0, 0.0]
                        elif ev == 'fight': col = [1.0, 0.0, 1.0]
                    
                    for _ in range(12):
                        box_colors.append(col)
                    offset += 8
                if box_points:
                    points = np.vstack(box_points)
                    lines = np.array(box_lines).astype(np.int32)
                    bbox_ls = o3d.geometry.LineSet()
                    bbox_ls.points = o3d.utility.Vector3dVector(points)
                    bbox_ls.lines = o3d.utility.Vector2iVector(lines)
                    bbox_ls.colors = o3d.utility.Vector3dVector(np.array(box_colors, dtype=np.float64))
                    vis.add_geometry(bbox_ls, reset_bounding_box=False)
            
            vis.update_geometry(pcd)
            # We don't need update_geometry(bg_pcd) unless we use it in other modes
            vis.update_renderer()
            
            i += 1
            
        vis.destroy_window()
    else:
        # Non-visualize mode: Logger is already initialized
        for i, f in enumerate(files[start_idx:], start=start_idx):
            pts, inten = load_points_with_intensity(f)
            # Default to full pipeline return
            proc_pts, labels, inten_out = pipe.process_frame(pts, inten)
            
            if pipe.last_timings:
                timings_logger.write(i, pipe.last_timings)
                
            if (i+1) % 10 == 0:
                try:
                    import json
                    with open(ckpt_path, "w", encoding="utf-8") as fw:
                        json.dump({"last_idx": i, "config": cfg}, fw, ensure_ascii=False, indent=2)
                except Exception:
                    pass
        print("done")

if __name__ == "__main__":
    main()
