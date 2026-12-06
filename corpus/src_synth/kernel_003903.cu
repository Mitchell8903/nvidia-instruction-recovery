// task: Graph property extraction (e.g., number of edges) (long count)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* edgeCount, const int* adjacencyList, int* offset, int nNodes) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= nNodes) return;

    long long edgeIndex = atomicAdd(edgeCount, 0);
    for (int i = offset[node]; i < offset[node + 1]; ++i) {
        int neighbor = adjacencyList[i];
        __syncthreads();
        if (threadIdx.x % 2 == 0 && neighbor > node) { // Introduce barrier divergence
            atomicAdd(&edgeCount[0], 1);
        }
        __syncthreads();
    }
}
