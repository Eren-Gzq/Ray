"""
generate_filtered_csv.py - 区域ROI过滤批处理脚本（保留强度列）

核心功能：
- 批量读取CSV帧并按三维ROI过滤坐标，保留其他列（如intensity）
- 兼容自动ROI与自定义范围字符串

关键接口：
- filter_points_roi(df: pandas.DataFrame, roi: dict): 返回过滤后的DataFrame
- list_frame_files(dirpath: str): 返回帧文件列表

参数规范：
- roi: 'auto' 或 'xmin,xmax,ymin,ymax,zmin,zmax'
- input_dir/output_dir: 目录路径，自动创建输出目录

修改记录：
v1.1 增加文件头说明与参数规范、异常信息改进
"""
import numpy as np
import glob
import os
import argparse
import pandas as pd

def load_points_and_intensity(filename):
    try:
        df = pd.read_csv(filename, usecols=['Point_X', 'Point_Y', 'Point_Z', 'intensity'])
        points = df[['Point_X', 'Point_Y', 'Point_Z']].to_numpy(dtype=np.float64)
        intensity = df['intensity'].to_numpy(dtype=np.float64)
        return points, intensity, df
    except Exception:
        data = np.genfromtxt(filename, delimiter=',', names=True, dtype=None, encoding='utf-8')
        points = np.stack([data['Point_X'], data['Point_Y'], data['Point_Z']], axis=1).astype(np.float64)
        intensity = data['intensity'].astype(np.float64)
        # Reconstruct dataframe for saving if needed, though read_csv is preferred
        df = pd.DataFrame(points, columns=['Point_X', 'Point_Y', 'Point_Z'])
        df['intensity'] = intensity
        return points, intensity, df

def filter_points_roi(df, roi):
    if roi is None:
        return df
        
    mask = np.ones(len(df), dtype=bool)
    if 'x' in roi:
        mask &= (df['Point_X'] >= roi['x'][0]) & (df['Point_X'] <= roi['x'][1])
    if 'y' in roi:
        mask &= (df['Point_Y'] >= roi['y'][0]) & (df['Point_Y'] <= roi['y'][1])
    if 'z' in roi:
        mask &= (df['Point_Z'] >= roi['z'][0]) & (df['Point_Z'] <= roi['z'][1])
    
    return df[mask]

def list_frame_files(dirpath):
    pattern = os.path.join(dirpath, "* (Frame *).csv")
    files = glob.glob(pattern)
    files.sort()
    return files

def main():
    parser = argparse.ArgumentParser(description="Generate filtered CSV files based on ROI.")
    parser.add_argument("--input_dir", default=os.path.join(os.getcwd(), "7"), help="Input directory containing CSV frames.")
    parser.add_argument("--output_dir", default=os.path.join(os.getcwd(), "7_filtered"), help="Output directory for filtered CSV frames.")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of frames to process.")
    parser.add_argument("--roi", type=str, default="auto", help="Region of interest: 'auto' or 'xmin,xmax,ymin,ymax,zmin,zmax'")
    
    args = parser.parse_args()
    
    roi = None
    if args.roi == "auto":
        roi = {'x': (-10, 10), 'y': (-10, 10), 'z': (-5, 10)}
    elif args.roi:
        try:
            parts = [float(x) for x in args.roi.split(',')]
            if len(parts) == 6:
                roi = {'x': (parts[0], parts[1]), 'y': (parts[2], parts[3]), 'z': (parts[4], parts[5])}
        except ValueError:
            print("Invalid ROI format. Ignoring.")

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
        print(f"Created output directory: {args.output_dir}")

    frame_files = list_frame_files(args.input_dir)
    if args.limit and args.limit > 0:
        frame_files = frame_files[:args.limit]
        
    print(f"Found {len(frame_files)} frames. Processing...")
    
    for i, fpath in enumerate(frame_files):
        fname = os.path.basename(fpath)
        out_path = os.path.join(args.output_dir, fname)
        
        try:
            # Read original full dataframe to preserve other columns if necessary, 
            # but for filtering we focus on coordinates
            df = pd.read_csv(fpath)
            
            # Apply filter
            filtered_df = filter_points_roi(df, roi)
            
            # Save
            filtered_df.to_csv(out_path, index=False)
            
            if (i + 1) % 10 == 0:
                print(f"Processed {i + 1}/{len(frame_files)} frames...")
                
        except Exception as e:
            print(f"Error processing {fname}: {e}")

    print("Done! Filtered files saved to:", args.output_dir)

if __name__ == "__main__":
    main()
