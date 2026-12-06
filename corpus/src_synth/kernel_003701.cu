// task: Graph contraction of edges (int new_graph)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* graph, int* new_graph, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    for (int j = 0; j < n; ++j) {
        if (graph[idx * n + j] != 0 && graph[j * n + idx] != 0) {
            new_graph[idx * n + j] = 1;
            __syncthreads();
        }
    }
}
