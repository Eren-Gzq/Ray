"""
generate_clustered_csv.py - 基于Pipeline的批处理脚本

核心功能：
- 使用与主程序相同的Pipeline进行全流程处理（过滤+去墙+去地+聚类）
- 直接读取原始数据，输出带有cluster列的清理后数据
- 保证批处理结果与实时运行结果一致

用法：
python generate_clustered_csv.py --input_dir "7" --output_dir "7_clustered"
"""
import numpy as np
import pandas as pd
import glob
import os
import argparse
from pcproc.config import default_config, load_config
from pcproc.pipeline import Pipeline

def load_points(filename):
    try:
        df = pd.read_csv(filename)
        # Check columns
        cols = ['Point_X', 'Point_Y', 'Point_Z']
        if not all(col in df.columns for col in cols):
            # Try parsing without header if needed, but assuming standard format
            pass
        points = df[cols].to_numpy(dtype=np.float64)
        intensity = np.zeros(len(points))
        if 'intensity' in df.columns:
            intensity = df['intensity'].to_numpy(dtype=np.float64)
        return points, intensity, df.columns
    except Exception as e:
        print(f"Error loading {filename}: {e}")
        return None, None, None

def main():
    parser = argparse.ArgumentParser(description="Process and cluster point cloud data using Pipeline.")
    parser.add_argument("--input_dir", default=os.path.join(os.getcwd(), "7"), help="Input directory (raw data).")
    parser.add_argument("--output_dir", default=os.path.join(os.getcwd(), "7_clustered"), help="Output directory.")
    parser.add_argument("--config", type=str, default=None, help="Path to config file.")
    
    # Override args
    parser.add_argument("--eps", type=float, default=None)
    parser.add_argument("--min_points", type=int, default=None)
    parser.add_argument("--voxel_size", type=float, default=None)
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input_dir):
        print(f"Input directory {args.input_dir} does not exist.")
        return

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
        print(f"Created output directory: {args.output_dir}")

    # Load Config
    cfg = default_config()
    if args.config and os.path.exists(args.config):
        cfg = load_config(args.config)
    
    # Overrides
    if args.eps is not None:
        cfg.setdefault('cluster', {})['eps'] = args.eps
    if args.min_points is not None:
        cfg.setdefault('cluster', {})['min_points'] = args.min_points
    if args.voxel_size is not None:
        cfg.setdefault('cluster', {})['voxel_size'] = args.voxel_size

    # Initialize Pipeline
    # Note: Pipeline keeps state (RoomFilter). 
    # If we want consistent batch processing, we should process sequentially.
    pipeline = Pipeline(cfg)
    
    # Files
    csv_files = glob.glob(os.path.join(args.input_dir, "* (Frame *).csv"))
    if not csv_files:
        csv_files = glob.glob(os.path.join(args.input_dir, "*.csv"))
    # Natural Sort (handle "Frame 1", "Frame 2", "Frame 10" correctly)
    import re
    def natural_key(string):
        return [int(s) if s.isdigit() else s for s in re.split(r'(\d+)', string)]
    
    csv_files.sort(key=natural_key)
    
    print(f"Found {len(csv_files)} files in {args.input_dir}. Processing...")
    
    # Track skipped frames for logging
    skipped_count = 0
    
    for i, fpath in enumerate(csv_files):
        fname = os.path.basename(fpath)
        out_path = os.path.join(args.output_dir, fname)
        
        points, intensity, cols = load_points(fpath)
        if points is None:
            continue
            
        if len(points) == 0:
            # Save empty
            pd.DataFrame(columns=['Point_X', 'Point_Y', 'Point_Z', 'cluster']).to_csv(out_path, index=False)
            continue
            
        # Process
        # Pipeline returns filtered points and labels
        # Note: Pipeline internally rounds coordinates to 4 decimals (0.1mm precision).
        # Note: Pipeline skips first 5 frames (returns empty).
        proc_pts, labels, _ = pipeline.process_frame(points, intensity)
        
        if len(proc_pts) == 0:
             skipped_count += 1
             # Save empty file for consistency
             pd.DataFrame(columns=['Point_X', 'Point_Y', 'Point_Z', 'cluster']).to_csv(out_path, index=False)
             continue
        
        # Save result
        # We construct a new DataFrame with X, Y, Z, cluster

        # Note: We lose other columns (like Doppler) because Pipeline filters points and we don't track the mapping back to original rows efficiently for all columns yet.
        # But for visualization, XYZ+Cluster is enough.
        
        out_df = pd.DataFrame(proc_pts, columns=['Point_X', 'Point_Y', 'Point_Z'])
        out_df['cluster'] = labels
        
        out_df.to_csv(out_path, index=False)
        
        if (i + 1) % 50 == 0:
            print(f"Processed {i + 1}/{len(csv_files)} frames...")
            
    print(f"Done! Files saved to {args.output_dir}")

if __name__ == "__main__":
    main()
