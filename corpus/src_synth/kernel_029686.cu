// task: Brute-force 2D Voronoi mapping with L2 cache hints for site coordinates (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float l2_distance(float sx, float sy, float px, float py) {
    return sqrtf((sx - px) * (sx - px) + (sy - py) * (sy - py));
}

extern "C" __global__ void kernel_entry(float* sites, float* output, int num_sites) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= gridDim.x * blockDim.x || y >= gridDim.y * blockDim.y) return;

    float min_dist = __FLT_MAX__;
    int nearest_site = -1;

    for (int i = 0; i < num_sites; ++i) {
        float sx = sites[i * 2];
        float sy = sites[i * 2 + 1];

        float dist = l2_distance(sx, sy, x, y);

        if (dist < min_dist) {
            min_dist = dist;
            nearest_site = i;
        }
    }

    output[y * gridDim.x * blockDim.x + x] = nearest_site; // WAW data race here
}
