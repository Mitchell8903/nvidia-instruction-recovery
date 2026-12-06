// task: Output squared distance to nearest 2D site (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* sites - array of 2D site coordinates
// bounds: int num_sites - number of 2D sites, gridDim.x * blockDim.x threads
// launch: 1D grid, 1D block

__device__ float squaredDistance(float x, float y, float sx, float sy) {
    return (x - sx) * (x - sx) + (y - sy) * (y - sy);
}

extern "C" __global__ void kernel_entry(float* sites, float* distances, int num_sites, float x, float y) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_sites) return;

    float min_dist = INFINITY;
    for (int i = 0; i < num_sites; ++i) {
        float sx = sites[i * 2];
        float sy = sites[i * 2 + 1];
        float dist = squaredDistance(x, y, sx, sy);
        if (dist < min_dist) {
            min_dist = dist;
        }
    }

    if (threadIdx.x % 2 == 0) __syncthreads(); // Barrier divergence
    distances[idx] = min_dist;
}
