// task: Calculate 2D Voronoi cell area and store per-site (float, atomic float add).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x: input X coordinates (const float*, r=1)
//         y: input Y coordinates (const float*, r=1)
//         sites_x: site X coordinates (const float*, r=1)
//         sites_y: site Y coordinates (const float*, r=1)
//         n_sites: number of sites (int, r=1)
//         output: array to store area per site (float*, r=1)
// bounds: max_grid_size = 1024, max_block_size = 512
// launch: gridDim.x * blockDim.x <= max_grid_size, blockDim.x <= max_block_size

__device__ float calculate_distance(float x, float y, float sx, float sy) {
    return sqrtf((x - sx) * (x - sx) + (y - sy) * (y - sy));
}

extern "C" __global__ void kernel_entry(const float* x, const float* y,
                                       const float* sites_x, const float* sites_y,
                                       int n_sites, float* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < gridDim.x * blockDim.x) {
        float xi = x[idx];
        float yi = y[idx];

        float min_distance = __FLT_MAX__;
        for (int i = 0; i < n_sites; ++i) {
            float sx = sites_x[i];
            float sy = sites_y[i];
            float distance = calculate_distance(xi, yi, sx, sy);
            if (distance < min_distance) {
                min_distance = distance;
            }
        }

        // Injected WAW data race
        output[idx] = min_distance * min_distance;  // Non-atomic write instead of atomicAdd
    }
}
