import os
import json

def load_config(path):
    with open(path, "r", encoding="utf-8") as fr:
        return json.load(fr)

def save_config(cfg, path):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fw:
        json.dump(cfg, fw, ensure_ascii=False, indent=2)

def default_config():
    return {
        "filters": {
            # Default ROI: [-10, 10] for x,y,z to remove extreme outliers
            "roi": {'x': (-10.0, 10.0), 'y': (-10.0, 10.0), 'z': (-10.0, 10.0)},
            "range_center": [0.0,0.0,0.0], 
            "range_min": None, 
            "range_max": None, 
            "intensity_min": None, 
            "intensity_max": None, 
            "enable_sor": True, 
            "sor_nb_neighbors": 50, 
            "sor_std_ratio": 1.0
        },
        "walls": {"max_planes": 5, "dist_thresh": 0.15, "min_ratio": 0.05, "min_wall_area": 5.0, "wall_angle_tol_deg": 15.0},
        "ground": {"dist_thresh": 0.15, "slope_tol_deg": 10.0, "floor_z_thresh": 0.3, "table_low": 0.5, "table_high": 1.0, "min_area_floor": 2.0, "min_area_table": 0.2, "max_iters": 5, "remove_table": False},
        "cluster": {"eps": 0.4, "min_points": 10, "voxel_size": 0.05, "refine_with_euclidean": True},
        "enable_walls": True,
        "enable_ground": True,
        "max_points_visual": 30000
    }
