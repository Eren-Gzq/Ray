I will fix the Room Calibration logic to strictly depend on the cleaned point cloud (after RANSAC) and update the ROI defaults as requested.

### 1. Fix Calibration Input Source (`pcproc/pipeline.py`)
The user identified a critical issue: calibration is currently using points that still contain statistical outliers or raw noise. I will modify the pipeline to ensure:
*   **Order of Operations**: 
    1.  Apply **Basic Filtering** (ROI, Voxel).
    2.  Apply **Statistical Outlier Removal (SOR)** explicitly during the calibration phase (frames 6-25) to remove distant noise.
    3.  Apply **Wall/Ground Removal** (RANSAC).
    4.  **ONLY THEN** pass the remaining points to `RoomFilter.add_calibration_frame()`.
*   This guarantees the `RoomFilter` learns from a clean "human activity zone" rather than a noisy raw cloud.

### 2. Update ROI Defaults (`pcproc/config.py` & `pcproc_app.py`)
*   **New Default**: Change the default ROI behavior to filter `x, y, z` within `[-10, 10]` meters. This acts as a coarse "sanity check" to remove extreme sensor artifacts.
*   **Logic**: 
    *   Update `default_config` to include this wide ROI by default.
    *   Ensure `enable_roi_filter` defaults to `True` (or is implicitly active for this coarse filter).
    *   Update argument parsing to allow overriding this default range easily.

### 3. Refine `RoomFilter` (`pcproc/room_filter.py`)
*   **Simplify**: Since the input points will now be pre-cleaned by the pipeline (SOR + RANSAC), the internal SOR inside `compute_bounds` is redundant. I will remove it or make it very lightweight.
*   **Focus**: The class will focus solely on calculating the OBB (Oriented Bounding Box) of the provided valid points.

### 4. Update Menu (`visualize_menu.py`)
*   Reflect the new default ROI values in the UI (e.g., pre-fill the ROI entry with `-10,10,-10,10,-10,10` if empty).

This plan ensures calibration is robust against noise and the ROI filter serves its new purpose of removing distant artifacts.