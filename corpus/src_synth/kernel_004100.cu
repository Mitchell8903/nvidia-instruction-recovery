// task: Triangle counting per edge using int common neighbors
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ int count_common_neighbors(int* offsets, int* edges, int u, int v) {
    int count = 0;
    for (int i = offsets[u]; i < offsets[u + 1]; ++i) {
        for (int j = offsets[v]; j < offsets[v + 1]; ++j) {
            if (edges[i] == edges[j]) {
                count++;
            }
        }
    }
    return count;
}

extern "C" __global__ void kernel_entry(int* offsets, int* edges, int* result, int n) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= n) return;

    for (int v = u + 1; v < n; ++v) {
        int common_neighbors = count_common_neighbors(offsets, edges, u, v);
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected barrier divergence
        atomicAdd(&result[u * n + v], common_neighbors);
        atomicAdd(&result[v * n + u], common_neighbors);
    }
}
