// task: Find nearest neighbor agent using uniform grid (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data (input float array), query (single input float), grid_size (int)
// bounds: data is a 1D array of floats, query is a single float, grid_size is positive
// launch: block size should be a power of two and at least 32

extern "C" __global__ void kernel_entry(float* data, float query, int grid_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size) return;

    float min_dist = __FLT_MAX__;
    for (int i = 0; i < grid_size; ++i) {
        float dist = data[i] - query;
        if (dist < 0) dist = -dist;
        if (dist < min_dist) min_dist = dist;
    }

    // Write the result back to global memory or shared memory
    extern __shared__ float sh_min_dist[];
    sh_min_dist[threadIdx.x] = min_dist;

    int n = threadIdx.x + 16; // Example condition that depends on threadIdx.x
    if (n < blockDim.x) {
        __syncthreads(); // Barrier divergence
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            if (sh_min_dist[threadIdx.x] > sh_min_dist[threadIdx.x + s]) {
                sh_min_dist[threadIdx.x] = sh_min_dist[threadIdx.x + s];
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) data[idx] = sh_min_dist[0];
}
