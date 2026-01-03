import numpy as np
import open3d as o3d

def remove_ground_table(points, cfg):
    """
    Remove ground plane while preserving tables, using a hybrid strategy:
    1. Pre-crop Z-axis (PassThrough) to focus on potential ground area.
    2. RANSAC plane segmentation to find the exact floor plane.
    3. Heuristic check (height/area) to distinguish floor from tables.

    Args:
        points (np.ndarray): Input point cloud (N, 3).
        cfg (dict): Configuration.
            - z_min (float): Min height for pre-crop (default 0.3).
            - z_max (float): Max height for pre-crop (default 2.2).
            - dist_thresh (float): RANSAC distance (default 0.15).
            - remove_table (bool): If True, remove tables too.
            - floor_z_thresh (float): Height threshold for confirming floor (default 0.3).

    Returns:
        tuple: (keep_indices, report)
    """
    if len(points) == 0:
        return np.arange(0, dtype=np.int64), []
    
    # --- Step 1: Pre-filter Z-axis (Optimization) ---
    # We create a mask for points within reasonable vertical bounds.
    # This matches generate_cleaned_csv2.0.py's logic of "crop box" but applied softly here.
    # Actually, generate_cleaned_csv2.0.py does a HARD crop. 
    # But here we want to return indices relative to ORIGINAL points.
    # So we shouldn't discard points permanently, just ignore them during ground search.
    
    z_min = float(cfg.get('z_min', 0.1)) # Lower bound for valid points (floor is usually near 0 or below z_min if defined as keep range)
    # Wait, z_min in generate_cleaned_csv2.0.py means "cut below this".
    # So ground is likely BELOW z_min.
    # But RANSAC finds the plane.
    # Let's stick to the user's requirement: "optimized ground cleaning".
    
    # Strategy:
    # 1. Use RANSAC on the WHOLE cloud (or a z-limited slice) to find the largest horizontal plane.
    # 2. If that plane is low enough, it's ground.
    
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    
    current_indices = np.arange(len(points), dtype=np.int64)
    kept_indices_list = []
    
    dist_thresh = float(cfg.get('dist_thresh', 0.15))
    floor_z_thresh = float(cfg.get('floor_z_thresh', 0.3)) # Planes below this are floor
    remove_table = bool(cfg.get('remove_table', False))
    table_min_h = 0.5
    table_max_h = 1.2
    
    report = []
    
    # Try to find up to 3 horizontal planes (Floor, Ceiling, Table)
    for _ in range(3):
        if len(pcd.points) < 100:
            break
            
        plane_model, inliers = pcd.segment_plane(distance_threshold=dist_thresh, ransac_n=3, num_iterations=1000)
        
        if len(inliers) < 50:
            break
            
        a, b, c, d = plane_model
        # Check if horizontal (normal vertical)
        # c is Z component. Vertical normal -> |c| near 1.
        if abs(c) < 0.8: 
            # Not horizontal (wall or slope). 
            # We must remove from search space to find ground, but KEEP in output.
            kept_indices_list.append(current_indices[inliers])
            pcd = pcd.select_by_index(inliers, invert=True)
            current_indices = np.delete(current_indices, inliers)
            continue
            
        # It is a horizontal plane. Check height.
        pts_in = np.asarray(pcd.points)[inliers]
        z_mean = np.mean(pts_in[:, 2])
        
        found_original_indices = current_indices[inliers]
        should_remove = False
        tag = 'unknown'
        
        # Logic:
        # 1. If z_mean < floor_z_thresh -> It's Floor. REMOVE.
        # 2. If remove_table is True AND z_mean in table range -> REMOVE.
        # 3. Else -> KEEP.
        
        if z_mean < floor_z_thresh:
            should_remove = True
            tag = 'floor'
        elif remove_table and (table_min_h <= z_mean <= table_max_h):
            should_remove = True
            tag = 'table'
        else:
            should_remove = False
            tag = 'high_horizontal' # e.g. ceiling or high shelf or table (if kept)
            
        if should_remove:
            report.append({'type': tag, 'z_mean': z_mean, 'count': len(inliers), 'action': 'remove'})
        else:
            report.append({'type': tag, 'z_mean': z_mean, 'count': len(inliers), 'action': 'keep'})
            kept_indices_list.append(found_original_indices)
            
        pcd = pcd.select_by_index(inliers, invert=True)
        current_indices = np.delete(current_indices, inliers)
        
    # Final cleanup: Z-axis hard crop (if enabled in cfg)
    # This mimics generate_cleaned_csv2.0.py's Passthrough
    # We apply this to the REMAINING points (current_indices)
    # But wait, kept_indices_list contains points we explicitly wanted to keep.
    # Should we crop them? Usually yes, ceiling is noise.
    
    z_min_cut = float(cfg.get('z_min', -999.0)) # Default no lower cut
    z_max_cut = float(cfg.get('z_max', 999.0))  # Default no upper cut
    
    # Combine everything we have so far (remaining + kept planes)
    final_indices_candidates = [current_indices]
    if kept_indices_list:
        final_indices_candidates.extend(kept_indices_list)
    all_candidates = np.concatenate(final_indices_candidates)
    
    # Apply hard Z limits to everything
    cand_pts = points[all_candidates]
    mask = (cand_pts[:, 2] >= z_min_cut) & (cand_pts[:, 2] <= z_max_cut)
    
    final_indices = all_candidates[mask]
    final_indices.sort()
    
    return final_indices, report
