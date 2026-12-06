// task: Hierarchical: Identify `k` closest pairs of clusters for parallel merging
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_distances: input distances between all cluster pairs (shared among blocks)
// bounds: gridDim.x * blockDim.x >= k, k is a power of 2
// launch: 1 block, k threads

__device__ float minDist(float a, float b) {
    return a < b ? a : b;
}

extern "C" __global__ void kernel_entry(float* d_distances, int k) {
    extern __shared__ float s_dist[];
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load distances into shared memory
    if (idx <= k * k - 1) {  // Change '<' to '<=' to introduce OOB read
        s_dist[threadIdx.x] = d_distances[idx];
    }
    __syncthreads();

    // Reduce to find the minimum distance in each block
    for (long long stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            s_dist[threadIdx.x] = minDist(s_dist[threadIdx.x], s_dist[threadIdx.x + stride]);
        }
        __syncthreads();
    }

    // Write the minimum distance to global memory
    if (threadIdx.x == 0) {
        d_distances[blockIdx.x] = s_dist[0];
    }
}
