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
                 min_hits=6,          # [微调] 稍微提高稳定帧数 (5->6)，过滤短时噪点  
                 max_age=30,          
                 static_thresh=0.25): # [微调] 再次提高运动死区 (0.2->0.25m)  
            
        self.next_id = 0    
        self.match_dist = match_dist    
        self.min_points = min_points    
        self.min_hits = min_hits    
        self.max_age = max_age    
        self.static_thresh = static_thresh    
    
        # 平滑参数    
        self.alpha_pos_move = 0.5       
        self.alpha_dim_move = 0.05   # [修改] 尺寸极难改变，防止闪烁  
            
        self.alpha_pos_static = 0.05   
        self.alpha_dim_static = 0.01   
            
        self.tracks = {}     
    
    def update(self, points, labels):    
        unique_labels = np.unique(labels)    
        measurements = []    
            
        for lbl in unique_labels:    
            if lbl == -1: continue    
            mask = (labels == lbl)    
            c_points = points[mask]    
            if len(c_points) < self.min_points: continue    
            
            # [新增] 二次聚类：检查该Label是否包含多个分离的物体  
            # 蓝色聚类可能是两个物体被误判为一个，这里尝试拆分  
            # 使用更严格的 eps (0.3m) 和更高的 min_points (5) 来断开稀疏连接  
            
            # 转换为 Open3D 点云进行快速聚类  
            sub_pcd = o3d.geometry.PointCloud()  
            sub_pcd.points = o3d.utility.Vector3dVector(c_points)  
              
            # [改进] 智能自适应聚类
            # 1. 先用宽松参数 (eps=0.4) 提取主体，防止单人被切碎
            sub_labels = np.array(sub_pcd.cluster_dbscan(eps=0.4, min_points=10, print_progress=False))  
              
            if len(sub_labels) == 0: continue  
              
            sub_unique = np.unique(sub_labels)  
              
            for sub_lbl in sub_unique:  
                if sub_lbl == -1: continue 
                  
                sub_mask = (sub_labels == sub_lbl)  
                sub_points = c_points[sub_mask]  
                
                # 计算包围盒
                min_b = np.min(sub_points, axis=0)
                max_b = np.max(sub_points, axis=0)
                dims = max_b - min_b
                
                # 2. 检查尺寸：如果物体过大 (例如宽度 > 1.0m)，说明是多人粘连
                # 此时启用强力拆分 (eps=0.2)
                if max(dims[0], dims[1]) > 1.0:
                    inner_pcd = o3d.geometry.PointCloud()
                    inner_pcd.points = o3d.utility.Vector3dVector(sub_points)
                    inner_labels = np.array(inner_pcd.cluster_dbscan(eps=0.2, min_points=5, print_progress=False))
                    
                    for i_lbl in np.unique(inner_labels):
                        if i_lbl == -1: continue
                        i_mask = (inner_labels == i_lbl)
                        i_points = sub_points[i_mask]
                        if len(i_points) < self.min_points: continue
                        
                        # 添加拆分后的 measurement
                        i_min = np.min(i_points, axis=0)
                        i_max = np.max(i_points, axis=0)
                        measurements.append({'pos': (i_min+i_max)/2.0, 'dims': i_max-i_min, 'label': lbl})
                else:
                    # 正常尺寸，直接添加
                    if len(sub_points) < self.min_points: continue
                    measurements.append({'pos': (min_b+max_b)/2.0, 'dims': dims, 'label': lbl})    
    
        # 关联匹配 (匈牙利算法)  
        track_ids = list(self.tracks.keys())    
        assigned_tracks = set()    
        assigned_meas = set()    
            
        if len(track_ids) > 0 and len(measurements) > 0:    
            # [改进] 组合匹配策略 (位置 + 尺寸)
            # 纯位置匹配容易在物体交错时出错，或者被噪点吸引
            
            # 1. 位置矩阵
            t_pos = np.array([self.tracks[tid]['pos'] for tid in track_ids])   
            m_pos = np.array([m['pos'] for m in measurements])    
            
            # 使用 3D 距离 (不仅仅是 2D)，防止楼层/高度干扰
            diff_pos = t_pos[:, None, :] - m_pos[None, :, :]    
            dist_pos = np.linalg.norm(diff_pos, axis=2)    
            
            # 2. 尺寸矩阵 (Box Size)
            t_dims = np.array([self.tracks[tid]['dims'] for tid in track_ids])
            m_dims = np.array([m['dims'] for m in measurements])
            
            diff_dims = t_dims[:, None, :] - m_dims[None, :, :]
            dist_dims = np.linalg.norm(diff_dims, axis=2)
            
            # 3. 综合代价矩阵
            # 距离权重 1.0, 尺寸权重 0.5 (尺寸差异大的不应该匹配)
            cost_matrix = dist_pos + 0.5 * dist_dims
            
            row_ind, col_ind = linear_sum_assignment(cost_matrix)    
                
            for r, c in zip(row_ind, col_ind):    
                # [微调] 基础距离阈值 2.0米 (非常宽容)
                # 但如果尺寸差异过大 (>1.2米)，也认为是错误匹配
                if dist_pos[r, c] < 2.0 and dist_dims[r, c] < 1.2:    
                    tid = track_ids[r]    
                    self.update_track_adaptive(tid, measurements[c])    
                    assigned_tracks.add(tid)    
                    assigned_meas.add(c)    
    
        # 新增追踪    
        for m_idx, meas in enumerate(measurements):    
            if m_idx not in assigned_meas:    
                self.create_track(meas)    
                    
        # 删除丢失    
        to_remove = []    
        for tid in self.tracks:    
            if tid not in assigned_tracks:    
                trk = self.tracks[tid]    
                trk['missed'] += 1    
                if not trk['is_static']:    
                     trk['pos'] += trk['velocity'] * 0.5 # 衰减预测  
    
                if trk['missed'] > self.max_age:    
                    to_remove.append(tid)    
            
        for tid in to_remove:    
            del self.tracks[tid]    
                
        return self.tracks    
    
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
            'history': deque(maxlen=10), # 记录最近10帧位置  
            'state_counter': 0     
        }    
        self.next_id += 1    
  
    def update_track_adaptive(self, tid, meas):    
        track = self.tracks[tid]    
        old_pos = track['pos'].copy()    
          
        # 1. 记录历史 (只记录XY)  
        track['history'].append(meas['pos'][:2])  
          
        # --- 核心改进：基于轨迹效率的运动判定 ---  
        is_moving_signal = False  
          
        # 计算相对于锚点的位移 (总位移)  
        dist_from_anchor = np.linalg.norm(meas['pos'][:2] - track['anchor_pos'][:2])  
          
        # [改进] 双阈值判定策略  
        # 1. 如果只是微小移动 (>0.2m)，必须走得很直 (efficiency > 0.6)，证明是人在走  
        # 2. 如果是大幅移动 (>0.5m)，则不需要太直 (efficiency > 0.2)，允许转弯或快速动作  
        # 3. 彻底过滤掉 原地抖动 (dist < 0.5 且 efficiency < 0.6)  
        
        if len(track['history']) >= 5:  
            hist_arr = np.array(track['history'])  
            # 计算每一步的距离  
            steps = np.linalg.norm(np.diff(hist_arr, axis=0), axis=1)  
            total_path = np.sum(steps)  
              
            # 计算起点(history[0])到终点(current)的距离  
            net_disp = np.linalg.norm(hist_arr[-1] - hist_arr[0])  
              
            # [关键算法] 轨迹效率 = 净位移 / 总路径  
            if total_path > 0:  
                efficiency = net_disp / total_path  
            else:  
                efficiency = 0  

            # 判定条件：  
            # 进一步收紧：微小移动 (>0.25) 需要极高的直线效率 (>0.7)
            # 大幅移动 (>0.6) 才可以放宽效率 (>0.3)
            if (dist_from_anchor > 0.25 and efficiency > 0.7) or \
               (dist_from_anchor > 0.6 and efficiency > 0.3):
                is_moving_signal = True  
            else:
                is_moving_signal = False
        else:  
            # 历史数据不足时，保守一点  
            if dist_from_anchor > 0.6:
                 is_moving_signal = True
            else:
                 is_moving_signal = False

        # 状态机更新  
        if track['is_static']:    
            if is_moving_signal:    
                track['state_counter'] += 1    
                # 适度回调：连续 6 帧 (0.6秒) 确认为有效移动，增加稳定性  
                if track['state_counter'] >= 6:    
                    track['is_static'] = False    
                    track['confirmed_human'] = True   
                    track['state_counter'] = 0    
            else:    
                track['state_counter'] = 0    
        else:    
            # 运动 -> 静止  
            if not is_moving_signal:    
                track['state_counter'] += 1    
                if track['state_counter'] >= 8:    
                    track['is_static'] = True    
                    track['anchor_pos'] = track['pos'] # 重置锚点  
                    track['state_counter'] = 0    
                    track['velocity'] = np.zeros(3)    
            else:    
                track['state_counter'] = 0    
  
        # 动态平滑  
        if track['is_static']:    
            alpha_p = self.alpha_pos_static    
            alpha_d = self.alpha_dim_static    
        else:    
            alpha_p = self.alpha_pos_move    
            alpha_d = self.alpha_dim_move    
    
        # Z轴特殊处理 (防止人蹲下时框飘在头上)  
        # 只有当Z变化真的很大，且XY也在动时，才更新Z  
        z_diff = abs(meas['pos'][2] - track['pos'][2])    
        current_alpha_z = alpha_p    
        if z_diff > 0.5 and not track['is_static']:    
            current_alpha_z = 0.8     
        elif track['is_static']:  
            current_alpha_z = 0.01 # 静止时 Z 轴锁死  
    
        # 更新位置  
        new_x = alpha_p * meas['pos'][0] + (1 - alpha_p) * track['pos'][0]    
        new_y = alpha_p * meas['pos'][1] + (1 - alpha_p) * track['pos'][1]    
        new_z = current_alpha_z * meas['pos'][2] + (1 - current_alpha_z) * track['pos'][2]    
            
        track['pos'] = np.array([new_x, new_y, new_z])    
        track['velocity'] = track['pos'] - old_pos    
            
        new_dims = alpha_d * meas['dims'] + (1 - alpha_d) * track['dims']    
        track['dims'] = new_dims    
            
        track['hits'] += 1    
        track['missed'] = 0    
        track['label'] = meas['label']    
    
# --- 渲染辅助函数 (保持不变) ---    
def get_tracker_ids_mesh(tracks):
    """
    生成 ID 文本的 TriangleMesh (3D 实体字)
    """
    combined_mesh = o3d.geometry.TriangleMesh()
    has_text = False
    
    # 缓存检查：如果 Open3D 版本支持 create_text
    try:
        if not hasattr(o3d.t.geometry.TriangleMesh, 'create_text'):
            return None
    except:
        return None

    scale_height = 0.4 # 目标文字高度 (米) [调整：减小尺寸]
    
    for tid, trk in tracks.items():
        # 过滤逻辑
        if trk['hits'] < 5: continue
        if trk['missed'] > 0: continue
        if not trk.get('confirmed_human', False): continue
            
        cx, cy, cz = trk['pos']
        dx, dy, dz = trk['dims']
        
        id_str = str(tid)
        
        try:
            # 1. 生成 Tensor Mesh
            # depth=1.0 是相对深度，稍后会一起缩放
            # [调整] 恢复较薄的厚度，看起来更精致
            mesh_t = o3d.t.geometry.TriangleMesh.create_text(id_str, depth=0.6)
            
            # 2. 转为 Legacy Mesh
            mesh = mesh_t.to_legacy()
            
            # 3. 归一化尺寸
            # 获取原始包围盒
            bbox = mesh.get_axis_aligned_bounding_box()
            extent = bbox.get_extent() # [width, height, depth]
            if extent[1] > 0:
                scale_factor = scale_height / extent[1]
                mesh.scale(scale_factor, center=(0,0,0))
            
            # 4. 颜色: 青色
            mesh.paint_uniform_color([0.0, 1.0, 1.0])
            
            # 5. 调整方向
            # [修改] 之前是直立 (绕X转90度)，导致俯视时看不清 (只看到一条线)。
            # 改为平躺 (XY平面) 并稍微倾斜，或者直接平躺。
            # 考虑到通常是俯视/斜视，让字平躺在盒子上最稳妥。
            # 如果需要更清楚，可以绕 X 轴转 -45 度 (面向斜上方)。
            
            # 方案 A: 平躺 (不旋转，默认就是 XY 平面)
            # 方案 B: 面向斜上方 (绕 X 轴 -30 度)
            # 这里采用方案 B，兼顾平视和俯视
            R = mesh.get_rotation_matrix_from_xyz((-np.pi/6, 0, 0)) # -30 degrees
            mesh.rotate(R, center=(0,0,0))
            
            # 6. 移动到位置
            # 先移动到自身中心
            center = mesh.get_center()
            mesh.translate(-center)
            
            # 再移动到目标位置 (头顶)
            # [调整] 降低悬浮高度
            target_pos = np.array([cx, cy, cz + dz/2.0 + 0.3])
            mesh.translate(target_pos)
            
            # 7. 合并
            combined_mesh += mesh
            has_text = True
            
        except Exception as e:
            print(f"Error creating text for ID {tid}: {e}")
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
        if trk['hits'] < 5: # [修改] 必须稳定存在5帧以上  
            continue    
    
        # 静止且未确认是人的，不显示  
        if trk.get('is_static', False) and not trk.get('confirmed_human', False):  
            continue  
          
        # 丢失的不显示  
        if trk['missed'] > 0:    
            continue    
                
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
                
        c = [1.0, 0.5, 0.0] # Orange    
                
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
    except Exception:    
        data = np.genfromtxt(filename, delimiter=',', names=True, dtype=None, encoding='utf-8')    
        points = np.stack([data['Point_X'], data['Point_Y'], data['Point_Z']], axis=1).astype(np.float64)    
        if 'cluster' in data.dtype.names:    
            cluster = data['cluster'].astype(np.int32)    
        else:    
            cluster = np.zeros(len(points), dtype=np.int32)    
    return points, cluster    
    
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
    files.sort()    
    return files    
    
def visualize_frames(frame_files, fps=10.0, lightness=0.5):    
    if not frame_files: return    

    # --- Pre-calculate global bounds for stable view ---
    print("Calculating global bounds...")
    all_points_sample = []
    step = max(1, len(frame_files) // 20)
    for i in range(0, len(frame_files), step):
        pts, _ = load_points_and_cluster(frame_files[i])
        if len(pts) > 0:
            if len(pts) > 1000: # Downsample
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
    # ---------------------------------------------------
    
    vis = o3d.visualization.Visualizer()    
    vis.create_window(window_name="Indoor Object Tracking")    
    vis.get_render_option().background_color = np.asarray([0, 0, 0])    
    vis.get_render_option().point_size = 2.0    
        
    pcd, labels = read_csv_to_pointcloud(frame_files[0], lightness=lightness)    
    vis.add_geometry(pcd)    

    # --- Apply Global View ---
    if has_bounds:
        view_ctl = vis.get_view_control()
        view_ctl.set_lookat(global_center)
        
        # Create dummy box to force zoom extents
        dummy = o3d.geometry.PointCloud()
        dummy.points = o3d.utility.Vector3dVector(np.vstack([min_bound, max_bound]))
        vis.add_geometry(dummy)
        vis.reset_view_point(True)
        vis.remove_geometry(dummy, reset_bounding_box=False)
        
        view_ctl.set_zoom(0.6)
        print("View aligned to global bounds.")
    # -------------------------
        
    # 初始化 Tracker    
    tracker = IndoorTracker()    
        
    bbox_lineset = None    
    ids_lineset = None # 新增：ID 几何体
        
    for f in frame_files:    
        if not vis.poll_events(): break    
                
        npcd, nlabels = read_csv_to_pointcloud(f, lightness=lightness)    
        points = np.asarray(npcd.points)    
            
        tracker.update(points, nlabels)    
            
        pcd.points = npcd.points    
        pcd.colors = npcd.colors    
        vis.update_geometry(pcd)    
            
        # 更新 BBox
        if bbox_lineset: vis.remove_geometry(bbox_lineset, reset_bounding_box=False)    
        bbox_lineset = get_tracker_bbox_lineset(tracker.tracks)    
        if bbox_lineset: vis.add_geometry(bbox_lineset, reset_bounding_box=False)    
        
        # 更新 IDs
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
