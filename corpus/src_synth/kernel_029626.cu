// task: Store nearest 2D site ID for a grid cell using float Euclidean distance.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   grid_dim - dimensions of the 2D grid (width, height)
// bounds: grid_dim.x > 0, grid_dim.y > 0
// launch: (grid_dim.x + 15) / 16 * (grid_dim.y + 15) / 16, 16, 16
extern "C" __global__ void kernel_entry(int* distances, int* site_ids, int grid_dim_x, int grid_dim_y) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= grid_dim_x * grid_dim_y) return;

    int x = gid % grid_dim_x;
    int y = gid / grid_dim_x;

    float min_dist = __FLT_MAX__;
    int nearest_site_id = -1;

    for (int sx = max(0, x - 1); sx <= min(grid_dim_x - 1, x + 1); ++sx) {
        for (int sy = max(0, y - 1); sy <= min(grid_dim_y - 1, y + 1); ++sy) {
            float dx = static_cast<float>(x - sx);
            float dy = static_cast<float>(y - sy);
            float dist = dx * dx + dy * dy;

            if (dist < min_dist) {
                nearest_site_id = sx + sy * grid_dim_x;  // Removed __syncthreads() here
                min_dist = dist;
            }
        }
    }

    distances[gid] = static_cast<int>(min_dist);
    site_ids[gid] = nearest_site_id;
}
