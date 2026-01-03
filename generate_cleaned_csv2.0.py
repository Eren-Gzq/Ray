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
                       z_min=0.3,            # 地面高度阈值 (米)  
                       z_max=2.2,            # 天花板高度阈值 (米)  
                       plane_dist_thresh=0.15,   
                       min_plane_ratio=0.05, # 平面必须占总点数的 5% 以上才切除（保护小物体）  
                       remove_walls=True,  
                       cluster_min_points=50, # 小于50个点的聚类视为噪声  
                       cluster_eps=0.25):     # 聚类搜索半径  
      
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
        return np.empty((0, 3))

    # --- STEP 2: 迭代移除大平面 (墙面) ---  
    # 策略：只移除“巨大”的垂直平面。如果是小物体的侧面，保留。  
    if remove_walls:  
        original_count = len(pcd.points)  
          
        # 最多尝试移除 5 面墙  
        for _ in range(5):  
            if len(pcd.points) < 100: break  
  
            plane_model, inliers = pcd.segment_plane(distance_threshold=plane_dist_thresh,  
                                                     ransac_n=3,  
                                                     num_iterations=1000)  
              
            # 如果找到的平面太小（例如只是柜子的侧面），就停止移除  
            if len(inliers) < original_count * min_plane_ratio:  
                break  
              
            # 检查法向量，只移除垂直的墙 (Normal Z 分量接近 0)  
            [a, b, c, d] = plane_model  
            # c 是 Z 轴分量。如果 abs(c) 很小，说明法线水平，平面垂直（是墙）  
            # 如果 abs(c) 很大，说明是水平面（桌子/床），我们要保留  
              
            if abs(c) < 0.5: # 是墙  
                pcd = pcd.select_by_index(inliers, invert=True)  
            else:  
                # 是水平面（可能是桌子顶面），保留它，但为了防止 RANSAC 死循环一直找到它，  
                # 在这个简单的循环里很难处理。  
                # 更好的方法是：如果发现是水平面，我们就不移除它，而是跳出循环  
                # 或者暂时把它的索引记下来，但这里简单选择跳出，保留物体顶面  
                break  
  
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
  
    return np.asarray(pcd.points)  
  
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
        cleaned_points = optimized_cleaning(points, 
                                            z_min=args.z_min, 
                                            z_max=args.z_max,
                                            min_plane_ratio=args.min_ratio)
        
        # 确保形状正确，防止空数组导致 DataFrame 创建失败
        if cleaned_points.shape[0] == 0:
             cleaned_points = np.empty((0, 3))
        elif cleaned_points.ndim == 1 and len(cleaned_points) > 0:
             # 理论上不应该发生，但为了保险
             cleaned_points = cleaned_points.reshape(-1, 3)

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
              
    print(f"Done. Output saved to {args.output_dir}")  
  
if __name__ == "__main__":  
    main()  
