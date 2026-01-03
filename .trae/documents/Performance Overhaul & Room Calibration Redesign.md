I will implement a major overhaul of the `RoomFilter` and `Pipeline` to maximize performance and improve calibration accuracy as requested.

### 1. Overhaul `RoomFilter` (`pcproc/room_filter.py`)
I will redesign the class to perform "One-Shot Learning" of the room structure during the first 10 frames:
*   **Aggressive Noise Cleaning**: Apply Statistical Outlier Removal (SOR) on the *accumulated* calibration cloud to identify and remove distant noise clusters once.
*   **Structural Analysis**:
    *   **Ground Learning**: Use RANSAC *once* during calibration to find the floor plane and store its parameters (height/tilt).
    *   **Wall Learning**: Project remaining points to the XY plane, use PCA to correct for rotation (as previously implemented but refined), and determine the exact room boundaries (OBB).
*   **Fast Runtime Filter**:
    *   Replace per-frame complex filtering with simple **Coordinate Thresholding**.
    *   **XYZ Crop**: Transform points to the aligned room space and simply check `min < xyz < max`.
    *   **Floor Cut**: Directly remove points below the learned floor height.

### 2. Optimize Pipeline (`pcproc/pipeline.py`)
*   **Calibration Phase (Frames 0-10)**: Accumulate data.
*   **Transition (Frame 11)**: Compute room structure (Walls, Floor, Safe Zone).
*   **High-Speed Mode (Frames 12+)**:
    *   **Bypass RANSAC**: Skip the expensive `remove_walls` and `remove_ground` functions. Instead, rely on the `RoomFilter`'s pre-calculated bounds.
    *   **Bypass per-frame SOR**: Rely on the learned spatial bounds to filter out distant noise, as requested.
    *   **Result**: The pipeline will essentially become `Downsample -> Coordinate Crop -> Cluster`, achieving >10 FPS easily.

### 3. Update Application (`pcproc_app.py` & `visualize_menu.py`)
*   Ensure the new calibration logic is enabled by default or via a "Auto-Calibrate" flag.
*   Update the menu to reflect that "Wall/Ground Removal" might be handled by calibration.

This approach moves the heavy lifting (RANSAC, SOR) to the initialization phase (first 1s), making the runtime extremely lightweight.