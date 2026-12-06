// task: Identify nearest 2D site with a restricted search radius (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float x - X coordinate of query point
//         float y - Y coordinate of query point
//         float radius - Search radius
//         float* sites_x - Array of X coordinates of candidate sites
//         float* sites_y - Array of Y coordinates of candidate sites
//         int num_sites - Number of candidate sites
// bounds: num_sites >= 1
// launch: blockDim.x = num_threads, gridDim.x = 1

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2));
}

extern "C" __global__ void kernel_entry(float x, float y, float radius, float* sites_x, float* sites_y, int num_sites, float* result_dist, int* result_index) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_sites) return;

    float min_dist = __FLT_MAX__;
    int min_idx = -1;
    for (int i = 0; i < num_sites; ++i) {
        float dist = distance(x, y, sites_x[i], sites_y[i]);
        if (dist <= radius && dist < min_dist) {
            min_dist = dist;
            min_idx = i;
        }
    }

    __shared__ float shared_min_dist[256];
    __shared__ int shared_min_idx[256];
    shared_min_dist[threadIdx.x] = min_dist;
    shared_min_idx[threadIdx.x] = min_idx;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            if (shared_min_dist[threadIdx.x + s] < shared_min_dist[threadIdx.x]) {
                shared_min_dist[threadIdx.x] = shared_min_dist[threadIdx.x + s];
                shared_min_idx[threadIdx.x] = shared_min_idx[threadIdx.x + s];
            }
        }
    }

    if (threadIdx.x == 0) {
        result_dist[blockIdx.x] = shared_min_dist[0]; // Removed __syncthreads() here
        result_index[blockIdx.x] = shared_min_idx[0];
    }
}
