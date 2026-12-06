// task: Find best ant's path using a single thread block with a reduction (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   dists - float array of distances between ants
// bounds: dists has at least gridDim.x * blockDim.x elements
// launch: 1 block with thread count equal to number of ants

__device__ float minf(float a, float b) {
    return a < b ? a : b;
}

extern "C" __global__ void kernel_entry(float* dists) {
    __shared__ float s_dists[256];
    int tid = threadIdx.x;
    int id = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    s_dists[tid] = dists[id];

    // Reduction to find the minimum distance
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_dists[tid] = minf(s_dists[tid], s_dists[tid + s]);
        }
    }

    // Write the result to global memory
    if (tid == 0) {
        dists[blockIdx.x] = s_dists[0];
    }
}
