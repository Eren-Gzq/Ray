import numpy as np
import open3d as o3d

class RoomFilter:
    """
    Learns the spatial bounds of the safe zone (human activity area) during calibration.
    
    Features:
    - Accumulates CLEANED points (after wall/ground removal) for N frames.
    - Computes OBB (Oriented Bounding Box) using PCA on these valid points.
    - Provides fast runtime filtering to this safe zone.
    """
    def __init__(self, calibration_frames=20):
        self.calibration_frames = calibration_frames
        self.accumulated_points = []
        
        # Learned Parameters
        self.bounds = None # {'min': [x,y,z], 'max': [x,y,z]} in aligned space
        self.rotation_matrix = None # 3x3 (World -> Aligned)
        self.center = None # [x,y,z]
        
        self.is_calibrated = False
        self.radar_inverted = False

    def set_hints(self, radar_inverted=False):
        self.radar_inverted = radar_inverted

    def add_calibration_frame(self, points):
        """
        Add a frame of points to the calibration buffer.
        IMPORTANT: These points should already be cleaned (walls/ground removed)
        """
        if self.is_calibrated:
            return
        
        # Downsample if too dense
        if len(points) > 5000:
            idx = np.random.choice(len(points), 5000, replace=False)
            pts = points[idx]
        else:
            pts = points
            
        self.accumulated_points.append(pts)

    def compute_bounds(self):
        """
        Compute Safe Zone Bounds from accumulated valid points.
        """
        if not self.accumulated_points:
            return
        
        all_pts = np.vstack(self.accumulated_points)
        if len(all_pts) < 50:
            # Not enough points to learn safe zone
            return

        # 1. PCA for Alignment
        # Even though walls are gone, the "activity cloud" usually aligns with room axes
        self.center = np.mean(all_pts, axis=0)
        pts_xy = all_pts[:, :2] - self.center[:2]
        cov = np.cov(pts_xy, rowvar=False)
        vals, vecs = np.linalg.eigh(cov)
        sort_idx = np.argsort(vals)[::-1]
        vecs = vecs[:, sort_idx]
        
        R_2d = vecs
        R = np.eye(3)
        R[:2, :2] = R_2d
        if np.linalg.det(R) < 0:
            R[:, 1] = -R[:, 1]
        self.rotation_matrix = R
        
        # 2. Compute Bounds in Aligned Space
        pts_centered = all_pts - self.center
        pts_aligned = pts_centered @ self.rotation_matrix
        
        # Use percentiles to determine the core activity volume
        # We assume outliers are already mostly gone due to RANSAC in calibration phase
        min_b = np.percentile(pts_aligned, 0.5, axis=0)
        max_b = np.percentile(pts_aligned, 99.5, axis=0)
        
        # 3. Add Safety Margin
        # Instead of shrinking (like in wall removal), we EXPAND slightly to ensure we don't
        # cut off valid limbs extending slightly outside the average zone.
        # But we must not expand into the walls/floor we just removed.
        # Actually, since 'all_pts' are valid points, we should be tight but inclusive.
        margin = 0.05
        min_b -= margin
        max_b += margin
        
        self.bounds = {
            'min': min_b,
            'max': max_b
        }
        self.is_calibrated = True
        self.accumulated_points = [] # Free memory

    def filter(self, points):
        """
        Fast crop using learned safe zone.
        """
        if not self.is_calibrated or self.bounds is None:
            return points, np.ones(len(points), dtype=bool)
        
        min_b = self.bounds['min']
        max_b = self.bounds['max']
        
        # Transform input points
        pts_centered = points - self.center
        pts_aligned = pts_centered @ self.rotation_matrix
        
        # Vectorized AABB check
        mask = np.all((pts_aligned >= min_b) & (pts_aligned <= max_b), axis=1)
        
        return points[mask], mask

    def get_room_box(self):
        """
        Returns 8 corners of the learned box in world coordinates.
        """
        if self.bounds is None:
            return None
        
        min_b = self.bounds['min']
        max_b = self.bounds['max']
        
        corners_aligned = np.array([
            [min_b[0], min_b[1], min_b[2]],
            [max_b[0], min_b[1], min_b[2]],
            [max_b[0], max_b[1], min_b[2]],
            [min_b[0], max_b[1], min_b[2]],
            [min_b[0], min_b[1], max_b[2]],
            [max_b[0], min_b[1], max_b[2]],
            [max_b[0], max_b[1], max_b[2]],
            [min_b[0], max_b[1], max_b[2]]
        ])
        
        corners_world = corners_aligned @ self.rotation_matrix.T + self.center
        return corners_world
