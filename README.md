# Indoor Radar Point Cloud Processing System

## 1. Project Overview
This system processes indoor mmWave radar point cloud data (CSV format) to detect, track, and analyze human behavior in real-time. It features a high-performance processing pipeline with background removal, clustering, and anomaly detection (falls, loitering, chasing/fighting).

**Key Capabilities:**
- **Real-time Processing**: Efficient pipeline handling raw CSV streams.
- **Advanced Background Removal**:
  - **Spatial Learning**: Automatically learns room boundaries and background features using the first **30 frames** (calibration phase).
  - **Iterative RANSAC**: Strictly removes walls and floors while preserving furniture (tables) if configured.
  - **Room Wireframe**: Visualizes the learned room bounds as a green wireframe box, optionally hiding wall/floor points for clarity.
- **Robust Tracking**:
  - **Prediction**: Uses Kalman/Linear prediction to maintain tracking during temporary occlusions (up to 20 frames).
  - **ID Association**: Consistent human ID tracking across frames.
- **Behavior Analysis**: Detects Falls, Loitering, and Chasing/Fighting with configurable thresholds.
- **Precision**: All coordinate data is processed and saved with **0.1mm precision** (4 decimal places).

## 2. Quick Start

### 2.1 GUI Launcher (Recommended)
The easiest way to use the system is via the graphical interface.

1. Run the launcher:
   ```bash
   python visualize_menu.py
   ```
2. **Configure Settings**:
   - **Input Directory**: Select the folder containing raw CSV files (e.g., `Data/7`).
   - **Visualization**:
     - **Show Background**: Toggle to see removed walls/floor in gray. Uncheck to see only people + room wireframe.
     - **Point Size**: Adjust point cloud visibility (Low/Med/High).
   - **Installation Hints**:
     - **Radar Inverted**: Check if the radar is mounted upside down (flips Z-axis).
     - **Diagonal View**: Check if the radar faces the room corner diagonally (improves room box fitting).
   - **Pipeline**:
     - **Voxel Filter**: Recommended ON (Size 0.05m) for performance.
     - **MinPts**: Adjust DBSCAN clustering density (default 10).
3. **Click "Start Processing"**.

### 2.2 Batch Processing (Headless)
To process a folder of CSVs and generate clustered output CSVs without visualization:

```bash
python generate_clustered_csv.py --input_dir "path/to/raw_data" --output_dir "path/to/output"
```
*Note: This script strictly follows the same cleaning logic as the main pipeline, including 4-decimal precision and room learning.*

## 3. Technical Details & Algorithms

### 3.1 Pipeline Stages (`pcproc/pipeline.py`)
1. **Frame Skipping**: The first **5 frames** are automatically discarded as sensor noise/initialization artifacts.
2. **Coordinate Transformation**: Handles inverted mounting (Z-flip) if configured.
3. **Voxel Downsampling**: Reduces point density using a voxel grid (default 5cm) to boost speed.
4. **Spatial Learning (RoomFilter)**:
   - Frames 6-35 are used to accumulate points and compute the **Room Bounding Box**.
   - **Room Wireframe**: Drawn based on the computed bounds.
   - **Optimization**: Once calibrated, points outside the room box are discarded instantly, skipping expensive per-frame RANSAC.
5. **Background Removal**:
   - **Walls**: Iterative RANSAC finds vertical planes. Normals are checked to ensure they are walls.
   - **Ground**: Hybrid approach (Z-cropping + RANSAC) to find the floor. Tables are distinguished by height/area and preserved.
6. **Clustering (DBSCAN)**: Groups points into human candidates.
7. **Tracking (IndoorTracker)**: Associates clusters with IDs. Lost targets are predicted for up to 20 frames.

### 3.2 Output Files
The system generates several files in the working directory:

- **`alerts.csv`**: Log of detected anomalies.
  - Columns: `Timestamp, Frame, EventType, TargetID, Details`
- **`timings.csv`**: Performance analysis log.
  - Columns: `frame, filter_ms, walls_ms, ground_ms, cluster_ms, total_ms, in_points, out_points`
  - Use this to identify bottlenecks (e.g., if `walls_ms` is high, enable Voxel Filter).
- **`trajectory_log.csv`**: Movement history of tracked targets.

## 4. Configuration Parameters

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `voxel_size` | 0.05 | Voxel grid size in meters. Increase to 0.1 for faster speed. |
| `min_points` | 10 | Minimum points to form a cluster (DBSCAN). |
| `eps` | 0.4 | Cluster search radius (meters). |
| `max_age` | 20 | Frames to keep tracking a lost target before deleting. |
| `fall_drop_ratio` | 0.5 | Height drop ratio to trigger fall detection. |
| `loiter_frames` | 50 | Frames (~5s) to trigger loitering alert. |

## 5. Troubleshooting

- **White Screen / Unresponsive**:
  - The visualization might be blocked by heavy processing.
  - **Fix**: Enable "Voxel Filter" (0.1) and disable "SOR Filter".
  - **Fix**: Check "Show Background" -> OFF to reduce rendering load.

- **Room Box is Wrong**:
  - If the green wireframe doesn't match the room:
    - Ensure the first 30 frames contain valid room data.
    - Try checking "Diagonal View" if the radar is in a corner.
    - Check "Radar Inverted" if mounted on the ceiling.

- **People Not Detected**:
  - Decrease `min_points` (e.g., to 5 or 8) if people are sparse.
  - Increase `eps` (e.g., to 0.5 or 0.6).

## 6. Code Structure
- `visualize_menu.py`: GUI Entry point.
- `pcproc_app.py`: CLI Entry point & Main Application Loop.
- `generate_clustered_csv.py`: Batch processing script.
- `pcproc/`: Core processing package.
  - `pipeline.py`: Orchestrator.
  - `room_filter.py`: Spatial learning & calibration.
  - `walls.py`, `ground.py`: Background removal algorithms.
  - `clustering.py`: DBSCAN & Refinement.
  - `tracker.py`: Kalman/Linear tracking.
