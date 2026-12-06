// task: Graph density check for sparse vs dense (bool is_dense)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   int* graph - Pointer to the adjacency matrix of the graph.
// bounds: The graph is assumed to be a square matrix with dimensions N x N, where 1 <= N <= 1024.
// launch: Launch with at least one block and one thread.

__device__ bool isDense(int* graph, int N) {
    long long count = 0;
    for (long long i = 0; i < N * N; ++i) {
        if (graph[i] != 0) {
            ++count;
        }
    }
    return (count >= (N * N) / 2);
}

extern "C" __global__ void kernel_entry(int* graph, bool* is_dense, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadIdx.x == 0) { // Divergent barrier
        if (idx < 1) {
            *is_dense = isDense(graph, N);
            __syncthreads(); // Barrier inside if block
        }
    }
}
