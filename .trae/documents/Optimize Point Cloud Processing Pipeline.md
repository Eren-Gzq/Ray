I have researched the codebase and formulated a plan to address your requests.

### 1. Create Documentation (`PIPELINE_EXPLANATION.md`)
I will create a detailed Markdown file explaining the current processing pipeline:
*   **Filtering**: Voxel downsampling, SOR (outlier removal), and Room Calibration (percentile-based AABB).
*   **Background Removal**: RANSAC-based Wall (vertical planes) and Floor (low horizontal planes) removal.
*   **Clustering**: DBSCAN + Euclidean Refinement (splitting disconnected components).
*   **Tracking**: Kalman Filter + Hungarian Matching + Anti-jitter logic.
*   **Behavior Analysis**: Fall detection (height drop), Loiter (static duration), Chase (speed+distance), Fight (proximity+variance).

### 2. Remove "Diagonal View" (Auxiliary Contour)
I will remove the code related to the diagonal view hint, which was used for room calibration but is no longer needed.
*   **Modify `pcproc_app.py`**: Remove the `--diagonal_view` argument.
*   **Modify `pcproc/pipeline.py`**: Stop passing the diagonal view hint to `RoomFilter`.
*   **Modify `pcproc/room_filter.py`**: Remove the `diagonal_view` attribute and its logic in `compute_bounds`.

### 3. Tighten Settings Connection
I found that the `clustering.py` module was ignoring some user settings and applying hardcoded values or redundant operations.
*   **Refactor `pcproc/clustering.py`**: 
    *   Remove the internal `voxel_downsample` call (it is already done in the pipeline).
    *   Remove the hardcoded `remove_radius_outlier` (SOR) call. This ensures the clustering stage strictly follows the pipeline's configuration.
*   **Refactor `pcproc/pipeline.py`**: Ensure downsampling is performed exactly once before clustering, respecting the user's `voxel_size` setting.

### 4. Optimize Performance
I will optimize the critical paths in filtering and clustering:
*   **Vectorization**: In `pcproc/clustering.py`, I will replace the slow Python loop in `refine_euclidean` with `scipy.sparse.csgraph.connected_components`. This will significantly speed up the refinement step for large clusters.
*   **Eliminate Redundancy**: By removing the double downsampling and double SOR filtering (mentioned in step 3), the pipeline will run faster.
*   **Tracking Optimization**: I will review `visualize_clusters2.py` to ensure it uses the optimized clustering outputs effectively.

This plan removes the requested feature, fixes the disconnected settings issue, and optimizes performance by removing redundancy and using faster algorithms.