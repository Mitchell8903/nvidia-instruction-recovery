// task: CC Shiloach-Vishkin pointer jumping (int parent array)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src(int[]): Input parent array to process.
// bounds: src is at least size 1, and contains valid indices within bounds of itself.
// launch: Grid stride loop over elements; block size must be <= max threads per block.

__device__ int find_root(int x, int* parent) {
    while (parent[x] != x) {
        x = parent[x];
    }
    return x;
}

extern "C" __global__ void kernel_entry(int* parent) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(blockDim.x * gridDim.x)) {
        return;
    }

    int root = find_root(idx, parent);
    // Removed __syncthreads() to introduce WAR race

    for (long long j = idx; j < static_cast<long long>(blockDim.x * gridDim.x); j += blockDim.x * gridDim.x) {
        if (parent[j] != j) {
            parent[j] = root;
        }
    }
}
