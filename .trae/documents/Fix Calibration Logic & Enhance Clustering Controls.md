I will implement the requested changes to fix the room calibration logic, remove the "remove table" feature, and enhance clustering customization.

### 1. Fix Room Calibration Logic (`pcproc/room_filter.py` & `pcproc/pipeline.py`)
*   **Calibration Source**: Instead of learning from raw points, the `RoomFilter` will now learn from **cleaned** points (after Wall/Ground removal) during the calibration phase.
*   **Logic Change**:
    *   **Phase 1 (Frames 6-25)**: Pipeline uses `remove_walls` and `remove_ground` (RANSAC) to clean points.
    *   **Learning**: `RoomFilter` accumulates these *already cleaned* points. Since walls and floor are already gone, the remaining points represent the "Safe Zone" (human activity area).
    *   **Computation**: `RoomFilter` calculates the bounding box of this activity area.
    *   **Phase 2 (Frames 26+)**: Pipeline switches to "Efficient Mode", cropping new frames to this learned "Safe Zone" box, skipping the expensive RANSAC steps.
*   **Refinement**: Ensure the learned box has a small safety margin added to accommodate slight movements, rather than shrinking it.

### 2. Visualization & Menu Cleanup (`visualize_menu.py`)
*   **Remove "Remove Table"**: Delete the checkbox variable and UI element for "不移除桌面".
*   **DBSCAN Parameters**: Add an entry for `Eps` (epsilon) in the UI, visible when DBSCAN is selected (or always visible).
*   **Colors**: Ensure "Clustered" and "Final" modes use consistent cluster/alert colors, not intensity-based coloring.

### 3. Improve HDBSCAN Stability (`pcproc/clustering.py`)
*   **Parameter Tuning**: Expose `min_cluster_size` and `min_samples` for HDBSCAN.
*   **Stability**: Set `allow_single_cluster=False` and tune `cluster_selection_epsilon` to prevent over-segmentation or noise merging.
*   **Fallback**: Ensure graceful fallback to DBSCAN if HDBSCAN fails or returns no clusters.

### 4. App Logic Update (`pcproc_app.py`)
*   **Remove Arguments**: Remove `--remove_table` argument support.
*   **Pass New Params**: Ensure `cluster_eps` is correctly passed to the clustering logic.
*   **Color Logic**: Force solid colors or cluster-ID colors for viz modes 4 and 5, ignoring intensity.

This plan directly addresses the user's request to make calibration depend on the cleaning step, remove the table feature, and improve clustering controls.