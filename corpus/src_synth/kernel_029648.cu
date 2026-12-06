// task: Store nearest 2D site ID and distance using float Chebyshev distance.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x, y - Coordinates of the point to find nearest neighbors for.
// bounds: Grid size is a power of two.
// launch: Grid size must be at least 2x2 and block size must be >= 16x16.
extern "C" __global__ void kernel_entry(float x, float y, int* site_ids, float* distances, int grid_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= grid_size || idy >= grid_size) return;

    const float px = static_cast<float>(idx);
    const float py = static_cast<float>(idy);

    float min_distance = 0.0f;
    int nearest_id = -1;

    for (int i = max(0, idx - 1); i <= min(grid_size - 1, idx + 1); ++i) {
        for (int j = max(0, idy - 1); j <= min(grid_size - 1, idy + 1); ++j) {
            const float dx = px - static_cast<float>(i);
            const float dy = py - static_cast<float>(j);
            const float dist = fmaxf(fabsf(dx), fabsf(dy));

            if (dist < min_distance || nearest_id == -1) {
                min_distance = dist;
                nearest_id = i + j * grid_size;
            }
        }
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected barrier divergence

    site_ids[idx + idy * grid_size] = nearest_id;
    distances[idx + idy * grid_size] = min_distance;
}
