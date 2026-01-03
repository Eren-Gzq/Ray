I have analyzed the performance issues and the room calibration logic. The current bottleneck is likely due to the heavy reliance on `SOR` (Statistical Outlier Removal) and inefficient filtering in the early stages. The room calibration also needs to be more robust against noise to avoid miscalculating the room orientation.

Here is the plan to address your requests:

### 1. Optimize Room Calibration (`pcproc/room_filter.py`)

* **Move Learning Phase**: Instead of learning from raw points, I will modify the pipeline to feed **background-removed points** (walls/floor cleared via RANSAC) into the `RoomFilter`. This prevents the floor and ceiling from skewing the PCA-based rotation calculation.

* **Robust PCA**: I will improve the PCA logic to be more resistant to outliers by performing a pre-filtering step (density-based or simple distance check) on the calibration data before computing covariance.

* **Z-Axis Handling**: Ensure the Z-axis bounds are calculated separately or loosely to avoid over-cropping valid targets near the floor/ceiling.

### 2. Accelerate Filtering (`pcproc/filters.py` & `pcproc/pipeline.py`)

* **Distance-based "Far" Noise Removal**:

  * Implement a fast, vectorized distance check (`np.linalg.norm`) to immediately discard points that are extremely far (> 10m or user-defined max range). This is much faster than SOR.

  * This will run *before* any other complex filtering.

* **Optimized SOR Strategy**:

  * Instead of running SOR on every frame, I will implement a logic to run it only on the **first 10 frames** to learn the "noise characteristics" or just use it to clean the calibration data.

  * For subsequent frames, replace SOR with a simple **Geometric Threshold Filter**: discard points that are isolated based on a simple grid occupancy check (faster than KDTree-based SOR) or just rely on the Room Filter's bounding box to crop out external noise.

* **XYZ Thresholding**: Add hard limits for X, Y, Z (e.g., `z > 3.0` or `z < -1.0`) as a very fast pre-filter to remove obvious outliers.

### 3. Refactor Pipeline Logic (`pcproc/pipeline.py`)

* **Calibration Input Change**: Update `process_frame` to pass points *after* wall/ground removal to the `RoomFilter` during the calibration phase.

* **Dynamic Filtering**:

  * Frames 0-10: Enable heavy SOR to clean data for calibration.

  * Frames 10+: Disable SOR, enable "Fast Noise Filter" (Distance/Box check).

* **Performance Counters**: Ensure all stages are timed correctly to verify the speedup.

### 4. Update UI (`visualize_menu.py`)

* The menu already has toggles, but I will ensure the default settings or internal logic reflects these optimizations (e.g., maybe "Enable SOR" becomes "Enable Initial SOR" or similar, though keeping the UI simple is better, I'll handle the logic internally).

This plan moves the heavy lifting to the initialization phase and relies on lightweight geometric checks for the runtime loop, which should restore your 10 FPS target.

