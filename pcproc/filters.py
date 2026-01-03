import numpy as np
import open3d as o3d
import pandas as pd

def _mask_roi(points, roi):
    if roi is None or len(points) == 0:
        return np.ones(len(points), dtype=bool)
    m = np.ones(len(points), dtype=bool)
    if 'x' in roi:
        m &= (points[:,0] >= roi['x'][0]) & (points[:,0] <= roi['x'][1])
    if 'y' in roi:
        m &= (points[:,1] >= roi['y'][0]) & (points[:,1] <= roi['y'][1])
    if 'z' in roi:
        m &= (points[:,2] >= roi['z'][0]) & (points[:,2] <= roi['z'][1])
    return m

def _mask_range(points, center, rmin, rmax):
    if len(points) == 0:
        return np.ones(0, dtype=bool)
    c = np.asarray(center, dtype=np.float64)
    if c.shape != (3,):
        c = np.zeros(3, dtype=np.float64)
    d = np.linalg.norm(points - c, axis=1)
    m = np.ones(len(points), dtype=bool)
    if rmin is not None:
        m &= d >= float(rmin)
    if rmax is not None:
        m &= d <= float(rmax)
    return m

def _mask_intensity(intensity, imin, imax):
    if len(intensity) == 0:
        return np.ones(0, dtype=bool)
    m = np.ones(len(intensity), dtype=bool)
    if imin is not None:
        m &= intensity >= float(imin)
    if imax is not None:
        m &= intensity <= float(imax)
    return m

def _statistical_filter(points, nb_neighbors=50, std_ratio=1.0):
    if len(points) == 0:
        return np.arange(0, dtype=np.int64)
    p = o3d.geometry.PointCloud()
    p.points = o3d.utility.Vector3dVector(points)
    p, ind = p.remove_statistical_outlier(nb_neighbors=int(nb_neighbors), std_ratio=float(std_ratio))
    return np.asarray(ind, dtype=np.int64)

def filter_points_np(points, intensity, cfg):
    pts = np.asarray(points, dtype=np.float64)
    inten = np.asarray(intensity, dtype=np.float64) if intensity is not None else np.ones(len(pts), dtype=np.float64)
    if len(pts) == 0:
        return pts, inten
    roi = cfg.get('roi')
    m_roi = _mask_roi(pts, roi)
    center = cfg.get('range_center', [0.0,0.0,0.0])
    rmin = cfg.get('range_min', None)
    rmax = cfg.get('range_max', None)
    m_rng = _mask_range(pts, center, rmin, rmax)
    imin = cfg.get('intensity_min', None)
    imax = cfg.get('intensity_max', None)
    m_int = _mask_intensity(inten, imin, imax)
    m = m_roi & m_rng & m_int
    pts = pts[m]
    inten = inten[m]
    if cfg.get('enable_sor', True):
        ind = _statistical_filter(pts, nb_neighbors=cfg.get('sor_nb_neighbors', 50), std_ratio=cfg.get('sor_std_ratio', 1.0))
        pts = pts[ind]
        inten = inten[ind] if len(inten) == len(m) else inten[:len(pts)]
    return pts, inten

def filter_points_df(df, cfg):
    if df is None or len(df) == 0:
        return df
    pts = df[['Point_X','Point_Y','Point_Z']].to_numpy(dtype=np.float64)
    inten = df['intensity'].to_numpy(dtype=np.float64) if 'intensity' in df.columns else np.ones(len(df), dtype=np.float64)
    pts2, inten2 = filter_points_np(pts, inten, cfg)
    out = pd.DataFrame(pts2, columns=['Point_X','Point_Y','Point_Z'])
    if 'intensity' in df.columns:
        out['intensity'] = inten2
    return out

