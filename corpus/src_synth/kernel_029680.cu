// task: Identify nearest site on a grid using `__shfl_down_sync` for warp-level min reduction (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   grid_size - total number of sites on the grid, pos - position of the query point, dists - output distances to nearest sites, out_indices - output indices of nearest sites
// bounds: grid_size is a power of two, pos is within [0, 2*grid_size-1], dists and out_indices are valid pointers for all threads
// launch: gridDim.x * blockDim.x == grid_size

__device__ float distance(float pos, float site) {
    return fabsf(pos - site);
}

extern "C" __global__ void kernel_entry(int grid_size, float pos, float* dists, int* out_indices) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size) return;

    float min_dist = distance(pos, static_cast<float>(idx));
    int min_idx = idx;

    // Warp-level reduction to find the nearest site
    for (int s = 16; s > 0; s >>= 1) {
        __syncthreads(); // Missing barrier here
        float dist_other = __shfl_down_sync(0xFFFFFFFF, dists[idx], s);
        if (dist_other < min_dist) {
            min_dist = dist_other;
            min_idx = __shfl_down_sync(0xFFFFFFFF, idx, s);
        }
    }

    dists[idx] = min_dist; // Race condition here
    out_indices[idx] = min_idx;
}
