I will implement the requested optimizations and features across the pipeline and visualization tools.

### 1. Visualization Menu (`visualize_menu.py`)
I will update the GUI to provide granular control over the new features:
*   **Clustering Method**: Add a dropdown to select between **DBSCAN** (default) and **HDBSCAN**.
*   **Tracking**: Add a checkbox to **Enable Kalman Filter** (default checked).
*   **Visualization Mode**: Add a selection (Radio Buttons or Combobox) for the 5 real-time visualization stages:
    1.  **Raw**: Original point cloud.
    2.  **Filtered**: After ROI, Voxel, and Room calibration.
    3.  **No Background**: After removing walls and ground.
    4.  **Clustered**: Foreground objects with clustering colors.
    5.  **Final**: Clustered + Behavior Detection (Alerts).
*   **Space to Pause**: Mention in the UI that pressing 'Space' pauses playback.

### 2. Clustering (`pcproc/clustering.py`)
*   **Integrate HDBSCAN**: I will add support for the `hdbscan` algorithm (using `hdbscan` library or `sklearn.cluster.HDBSCAN`).
*   **Selection Logic**: Update `cluster_people` to dispatch to the correct algorithm based on the configuration.

### 3. Room Filter Optimization (`pcproc/room_filter.py`)
*   **PCA-based Alignment**: I will improve `compute_bounds` to handle rotated rooms. Instead of a simple Axis-Aligned Bounding Box (AABB) which fails when the sensor is rotated, I will:
    1.  Project calibration points to the XY plane.
    2.  Use PCA to find the dominant room axes (Principal Components).
    3.  Compute the bounding box in this *aligned* coordinate system.
    4.  Apply this rotation-aware filtering in the `filter` method.

### 4. Pipeline Refactoring (`pcproc/pipeline.py`)
*   **Intermediate Stages**: I will modify `process_frame` to optionally return intermediate point clouds (Raw, Filtered, NoBG) to support the new visualization modes without redundant computation.

### 5. Application Logic (`pcproc_app.py`)
*   **Argument Parsing**: Add support for `--cluster_method`, `--enable_kalman`, and `--viz_mode`.
*   **Pause Feature**: Implement a 'Space' key callback in the Open3D visualization loop to toggle a pause state.
*   **Stage Visualization**: Update the render loop to display the specific point cloud stage requested by the user.

### 6. Tracking (`visualize_clusters2.py`)
*   **Kalman Toggle**: Update `IndoorTracker` to respect the `enable_kalman` flag. If disabled, it will skip the prediction step, relying solely on matching.

This plan covers all your requests: performance optimization (via correct bounds), granular control, real-time stage visualization, and improved room calibration.