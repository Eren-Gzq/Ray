import numpy as np
import open3d as o3d

def remove_walls(points, cfg):
    """
    Remove vertical walls using iterative RANSAC plane segmentation.
    Strictly follows logic from generate_cleaned_csv2.0.py.
    
    Args:
        points (np.ndarray): Input point cloud (N, 3).
        cfg (dict): Configuration dictionary.
            - max_planes (int): Max number of wall planes to remove (default: 5).
            - dist_thresh (float): RANSAC distance threshold (default: 0.15).
            - min_ratio (float): Plane must have > min_ratio * total_points to be removed (default: 0.05).
            - wall_angle_tol_deg (float): Ignored here, using hardcoded normal check < 0.5 as per reference.

    Returns:
        tuple: (keep_indices, report)
            - keep_indices (np.ndarray): Indices of points to KEEP.
            - report (list): Debug info.
    """
    if len(points) == 0:
        return np.arange(0, dtype=np.int64), []
    
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    
    # Track original indices
    current_indices = np.arange(len(points), dtype=np.int64)
    kept_indices_list = []
    
    max_planes = int(cfg.get('max_planes', 5))
    dist_thresh = float(cfg.get('dist_thresh', 0.15))
    min_ratio = float(cfg.get('min_ratio', 0.05))
    
    original_count = len(points)
    report = []
    
    for _ in range(max_planes):
        if len(pcd.points) < 100:
            break
            
        plane_model, inliers = pcd.segment_plane(distance_threshold=dist_thresh, ransac_n=3, num_iterations=1000)
        
        # Stop if plane is too small relative to ORIGINAL count (strict check)
        if len(inliers) < original_count * min_ratio:
            break
            
        a, b, c, d = plane_model
        # Normal vector n = [a, b, c]
        # c is the Z-component. 
        # If abs(c) is small (< 0.5), the normal is horizontal -> plane is vertical -> WALL.
        # If abs(c) is large (>= 0.5), the normal is vertical -> plane is horizontal -> TABLE/FLOOR.
        
        found_original_indices = current_indices[inliers]
        
        if abs(c) < 0.5:
            # It is a wall. Remove it.
            report.append({'type': 'wall', 'count': len(inliers), 'normal_z': c})
            # Do not add to kept_indices_list
        else:
            # It is a horizontal plane (table top, etc.). KEEP it.
            # But remove from pcd search space so we don't find it again.
            report.append({'type': 'horizontal_kept', 'count': len(inliers), 'normal_z': c})
            kept_indices_list.append(found_original_indices)
            
        # Remove inliers from pcd for next iteration
        pcd = pcd.select_by_index(inliers, invert=True)
        current_indices = np.delete(current_indices, inliers)

    # Combine remaining points + kept horizontal planes
    final_indices = [current_indices]
    if kept_indices_list:
        final_indices.extend(kept_indices_list)
        
    result_indices = np.concatenate(final_indices)
    result_indices.sort()
    
    return result_indices, report
