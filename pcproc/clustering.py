import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

try:
    import hdbscan
    HAS_HDBSCAN = True
except ImportError:
    HAS_HDBSCAN = False

def voxel_downsample(points, voxel_size):
    if voxel_size is None or voxel_size <= 0.0 or len(points) == 0:
        return points
    idx = np.floor(points / voxel_size).astype(np.int64)
    uniq, inv = np.unique(idx, axis=0, return_inverse=True)
    counts = np.bincount(inv)
    sx = np.bincount(inv, weights=points[:,0])
    sy = np.bincount(inv, weights=points[:,1])
    sz = np.bincount(inv, weights=points[:,2])
    px = sx / counts
    py = sy / counts
    pz = sz / counts
    return np.stack([px, py, pz], axis=1)

def perform_clustering(points, eps=0.4, min_points=10):
    """
    Cluster points using DBSCAN.
    """
    if len(points) == 0:
        return np.empty((0,), dtype=np.int32)
    p = o3d.geometry.PointCloud()
    p.points = o3d.utility.Vector3dVector(points)
    labels = np.array(p.cluster_dbscan(eps=eps, min_points=min_points, print_progress=False))
    if labels.ndim == 0:
        labels = np.empty((0,), dtype=np.int32)
    return labels.astype(np.int32)

def perform_hdbscan_clustering(points, min_cluster_size=10, min_samples=None):
    """
    Cluster points using HDBSCAN with stability enhancements.
    """
    if len(points) == 0:
        return np.empty((0,), dtype=np.int32)
    
    if not HAS_HDBSCAN:
        print("Warning: hdbscan module not found, falling back to DBSCAN.")
        return perform_clustering(points, eps=0.4, min_points=min_cluster_size)
        
    # Enhanced HDBSCAN parameters
    # allow_single_cluster=False helps prevent merging everything into one giant noise cluster
    # cluster_selection_epsilon ensures clusters are not merged if they are spatially distinct
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        allow_single_cluster=False,
        cluster_selection_epsilon=0.2 # Small epsilon to prevent over-merging
    )
    
    try:
        labels = clusterer.fit_predict(points)
    except Exception as e:
        print(f"HDBSCAN failed: {e}. Falling back to DBSCAN.")
        return perform_clustering(points, eps=0.4, min_points=min_cluster_size)
        
    return labels.astype(np.int32)

def refine_euclidean(points, labels, radius=0.3, min_points=10):
    if len(points) == 0:
        return labels
    out = labels.copy()
    max_lbl = int(np.max(labels)) if len(labels) > 0 else -1
    uniq = np.unique(labels)
    
    for lbl in uniq:
        if lbl == -1:
            continue
            
        idx = np.where(labels == lbl)[0]
        if len(idx) < min_points:
            continue
            
        pts = points[idx]
        tree = cKDTree(pts)
        
        pairs = tree.query_pairs(r=radius, output_type='ndarray')
        
        if len(pairs) == 0:
            n_components = len(pts)
            component_labels = np.arange(len(pts))
        else:
            row = pairs[:, 0]
            col = pairs[:, 1]
            data = np.ones(len(row), dtype=bool)
            graph = csr_matrix((data, (row, col)), shape=(len(pts), len(pts)))
            n_components, component_labels = connected_components(csgraph=graph, directed=False, return_labels=True)
        
        if n_components > 1:
            counts = np.bincount(component_labels)
            for i_comp in range(n_components):
                if counts[i_comp] >= min_points:
                    max_lbl += 1
                    comp_mask = (component_labels == i_comp)
                    out[idx[comp_mask]] = max_lbl
                
    return out

def cluster_people(points, cfg):
    """
    Main clustering pipeline: DBSCAN/HDBSCAN -> Refine.
    """
    method = str(cfg.get('method', 'dbscan')).lower()
    min_points = int(cfg.get('min_points', 10))
    refine = bool(cfg.get('refine_with_euclidean', True))
    
    if len(points) == 0:
        return points, np.array([], dtype=np.int32)
    
    if method == 'hdbscan':
        # Use min_points as min_cluster_size
        # Use a slightly smaller value for min_samples to allow non-core points
        ms = max(1, min_points // 2)
        labels = perform_hdbscan_clustering(points, min_cluster_size=min_points, min_samples=ms)
    else:
        eps = float(cfg.get('eps', 0.4))
        labels = perform_clustering(points, eps=eps, min_points=min_points)
    
    if refine:
        r = 0.3
        if method == 'dbscan':
            eps = float(cfg.get('eps', 0.4))
            r = max(0.2, eps*0.8)
        # For HDBSCAN, use a reasonable default or derive from density assumptions
        elif method == 'hdbscan':
             r = 0.3
             
        labels = refine_euclidean(points, labels, radius=r, min_points=min_points)
        
    return points, labels
