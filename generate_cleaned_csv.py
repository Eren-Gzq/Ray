""" 
generate_cleaned_csv.py - 点云清理与墙面移除脚本（保留高度阈值） 
 
核心功能： 
- 直通滤波裁剪地面与天花板，迭代RANSAC移除大面积垂直墙面 
- 半径离群去噪与DBSCAN簇筛选，导出清理后的坐标数据 
 
关键接口： 
- optimized_cleaning(points: np.ndarray, z_min: float, z_max: float, plane_dist_thresh: float, min_plane_ratio: float, remove_walls: bool, cluster_min_points: int, cluster_eps: float): 返回清理后点云 
- main(): 读取输入目录并批量生成清理CSV 
 
参数规范： 
- z_min/z_max: 米，直通滤波高度范围，默认0.3/2.2 
- plane_dist_thresh: 米，RANSAC距离阈值，默认0.15 
- min_plane_ratio: [0,1]，平面占比阈值，默认0.05 
- min_wall_area: 平面投影面积阈值，默认5㎡ 
- wall_angle_tol_deg: 角度容差，默认±15° 
- max_main_walls: 主墙面记录数量，默认4 
 
修改记录： 
v1.1 增加文件头说明、墙面面积与角度判定、主墙面记录与参数化 
""" 
import numpy as np  
import open3d as o3d  
import pandas as pd  
import glob  
import os  
import argparse  
  
def load_points(filename):  
    try:  
        # 读取所有列，保留 intensity 用于后续可视化（如果需要保存回去）  
        df = pd.read_csv(filename)  
        points = df[['Point_X', 'Point_Y', 'Point_Z']].to_numpy(dtype=np.float64)  
        return points, df  
    except Exception as e:  
        print(f"Error loading {filename}: {e}")  
        return None, None  
  
def optimized_cleaning(points,   
                       z_min=0.3,  
                       z_max=2.2,  
                       plane_dist_thresh=0.15,   
                       min_plane_ratio=0.05,  
                       remove_walls=True,  
                       cluster_min_points=50,  
                       cluster_eps=0.25,  
                       min_wall_area=5.0,  
                       wall_angle_tol_deg=15.0,  
                       max_main_walls=4,  
                       walls_out=None):  
      
    # 1. Convert to Open3D PointCloud  
    pcd = o3d.geometry.PointCloud()  
    pcd.points = o3d.utility.Vector3dVector(points)  
      
    # 记录原始索引，以便最后映射回 DataFrame  
    # 这是一个这种方法的难点，为了简单起见，我们在 Open3D 内部处理，最后只返回剩下的点  
    # 如果必须保留 CSV 的其他列（如 intensity），需要复杂的索引映射。  
    # 下面逻辑为了效果优先，仅处理 XYZ 坐标。  
      
    # --- STEP 1: 直通滤波 (Passthrough Filter) ---  
    # 直接根据 Z 轴切除地面和天花板，保留中间层  
    # 假设 Z 轴向上  
    bbox = pcd.get_axis_aligned_bounding_box()  
    min_bound = bbox.get_min_bound()  
    max_bound = bbox.get_max_bound()  
      
    # 设置裁剪范围  
    min_bound[2] = z_min  
    max_bound[2] = z_max  
      
    # 裁剪  
    crop_box = o3d.geometry.AxisAlignedBoundingBox(min_bound, max_bound)  
    pcd = pcd.crop(crop_box)  
      
    if len(pcd.points) == 0:  
        return np.empty((0, 3), dtype=np.float64)  
  
    if remove_walls:  
        original_count = len(pcd.points)  
        walls = []  
        for _ in range(5):  
            if len(pcd.points) < 100:  
                break  
            plane_model, inliers = pcd.segment_plane(distance_threshold=plane_dist_thresh, ransac_n=3, num_iterations=1000)  
            if len(inliers) < original_count * min_plane_ratio:  
                break  
            a, b, c, d = plane_model  
            n = np.array([a, b, c], dtype=np.float64)  
            nz = np.array([0.0, 0.0, 1.0], dtype=np.float64)  
            cosang = np.clip(np.abs(np.dot(n/np.linalg.norm(n), nz)), 0.0, 1.0)  
            ang_deg = np.degrees(np.arccos(cosang))  
            pts_in = np.asarray(pcd.points)[inliers]  
            if len(pts_in) < 3:  
                break  
            ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)  
            if np.allclose(np.abs(np.dot(n/np.linalg.norm(n), ref)), 1.0, atol=1e-3):  
                ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)  
            u = np.cross(n, ref)  
            if np.linalg.norm(u) < 1e-8:  
                ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)  
                u = np.cross(n, ref)  
            u = u/np.linalg.norm(u)  
            v = np.cross(n, u)  
            v = v/np.linalg.norm(v)  
            proj_u = pts_in @ u  
            proj_v = pts_in @ v  
            len_u = np.max(proj_u) - np.min(proj_u)  
            len_v = np.max(proj_v) - np.min(proj_v)  
            area = float(len_u * len_v)  
            is_wall = (abs(90.0 - ang_deg) <= wall_angle_tol_deg) and (area >= min_wall_area)  
            if is_wall:  
                walls.append({'area': area, 'angle_deg': ang_deg, 'count': len(inliers)})  
                pcd = pcd.select_by_index(inliers, invert=True)  
            else:  
                break  
        if walls_out is not None and isinstance(walls_out, list):  
            walls.sort(key=lambda x: x['area'], reverse=True)  
            for w in walls[:max_main_walls]:  
                walls_out.append(w)  
  
    # --- STEP 3: 半径离群点移除 (去除稀疏噪点) ---  
    # 比统计滤波更能去除空中的“飞点”  
    pcd, _ = pcd.remove_radius_outlier(nb_points=10, radius=0.3)  
  
    # --- STEP 4: DBSCAN 聚类 (去除残留碎片) ---  
    # 墙面被切除后，通常会留下边缘的一圈点，这些点不连贯。  
    # 物体通常是连贯的一团。  
    if len(pcd.points) > 0:  
        labels = np.array(pcd.cluster_dbscan(eps=cluster_eps, min_points=cluster_min_points, print_progress=False))  
          
        # labels == -1 是噪声  
        # 我们只保留属于有效聚类（label >= 0）的点  
        valid_indices = np.where(labels >= 0)[0]  
        pcd = pcd.select_by_index(valid_indices)  
  
    pts = np.asarray(pcd.points)
    if pts.ndim == 1:
        pts = pts.reshape(-1, 3)
    return pts  
  
def main():  
    parser = argparse.ArgumentParser(description="Optimized Point Cloud Cleaning")  
    parser.add_argument("--input_dir", default=os.path.join(os.getcwd(), "7_filtered"), help="Input dir")  
    parser.add_argument("--output_dir", default=os.path.join(os.getcwd(), "7_cleaned"), help="Output dir")  
      
    # 参数调整建议：  
    # z_min: 根据你的雷达安装高度，如果是放在地面机器人上，可能需要设为 0.1 或 0.2  
    # z_max: 人一般不超过 2米，设为 2.2 可以去掉天花板  
    parser.add_argument("--z_min", type=float, default=0.3, help="Min height (cut floor)")  
    parser.add_argument("--z_max", type=float, default=2.2, help="Max height (cut ceiling)")  
    parser.add_argument("--min_ratio", type=float, default=0.05, help="Plane detection ratio (5%)")  
    parser.add_argument("--min_wall_area", type=float, default=5.0, help="Minimum wall area (m^2)")  
    parser.add_argument("--wall_angle_tol_deg", type=float, default=15.0, help="Wall angle tolerance (deg)")  
    parser.add_argument("--max_main_walls", type=int, default=4, help="Max main walls to record")  
    parser.add_argument("--report_walls", type=lambda x: str(x).lower() in ['1','true','yes'], default=False, help="Write walls report JSON")  
      
    args = parser.parse_args()  
      
    input_dir = args.input_dir  
    # 兼容 fallback 路径  
    if not os.path.exists(input_dir):  
        fallback = os.path.join(os.getcwd(), "7")  
        if os.path.exists(fallback):  
            input_dir = fallback  
              
    if not os.path.exists(args.output_dir):  
        os.makedirs(args.output_dir)  
  
    csv_files = glob.glob(os.path.join(input_dir, "* (Frame *).csv"))  
    csv_files.sort()  
      
    print(f"Processing {len(csv_files)} files...")  
      
    for i, fpath in enumerate(csv_files):  
        fname = os.path.basename(fpath)  
        out_path = os.path.join(args.output_dir, fname)  
          
        points, df = load_points(fpath)  
        if points is None or len(points) == 0:  
            continue  
              
        # 执行优化后的清理  
        walls_buf = []  
        cleaned_points = optimized_cleaning(points, z_min=args.z_min, z_max=args.z_max, plane_dist_thresh=0.15, min_plane_ratio=args.min_ratio, remove_walls=True, cluster_min_points=50, cluster_eps=0.25, min_wall_area=args.min_wall_area, wall_angle_tol_deg=args.wall_angle_tol_deg, max_main_walls=args.max_main_walls, walls_out=walls_buf)  
          
        # 保存结果  
        # 注意：由于经过了多次裁剪和聚类，原来的 DataFrame索引已经乱了。  
        # 为了简单，我们只保存 XYZ。如果需要 Intensity，需要做最近邻匹配(KDTree)找回颜色，  
        # 但通常看形状 XYZ 就够了。  
        final_df = pd.DataFrame(cleaned_points, columns=['Point_X', 'Point_Y', 'Point_Z'])  
          
        # 为了让可视化脚本能运行，添加一个假的 intensity (全为1) 或者不加  
        final_df['intensity'] = 1.0   
          
        final_df.to_csv(out_path, index=False)  
          
        if (i+1) % 10 == 0:  
            print(f"Processed {i+1}/{len(csv_files)}")  
        if args.report_walls and len(walls_buf) > 0:  
            try:  
                import json  
                with open(os.path.join(args.output_dir, "walls_report.json"), "w", encoding="utf-8") as fw:  
                    json.dump(walls_buf, fw, ensure_ascii=False, indent=2)  
            except Exception:  
                pass  
              
    print(f"Done. Output saved to {args.output_dir}")  
  
if __name__ == "__main__":  
    main()  
