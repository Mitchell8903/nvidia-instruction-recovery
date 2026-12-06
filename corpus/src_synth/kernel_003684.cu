// task: Maximum clique finding for small graphs (int clique_size)
// injection_type: safe

#include <cuda_runtime.h>

// args:   graph_data: input graph adjacency matrix in shared memory
//         n:        number of vertices in the graph
//         result:   output variable to store the size of the maximum clique
// bounds: n <= 1024 (graph is small, fits in shared memory)
// launch: grid-stride loop with block size N x 1, where N <= 64

__device__ int find_clique(int* graph_data, int n) {
    __shared__ int clique[1024];
    int tid = threadIdx.x;
    
    if (tid < n) {
        clique[tid] = 0;
    }
    __syncthreads();

    for (int i = 0; i < n; ++i) {
        if ((graph_data[i * n + tid] & (1 << tid)) != 0) {
            clique[tid] = max(clique[tid], clique[i] + 1);
        }
    }

    __syncthreads();
    int local_max = clique[tid];
    for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
        if (tid < offset) {
            local_max = max(local_max, clique[tid + offset]);
        }
        __syncthreads();
    }

    return local_max;
}

extern "C" __global__ void kernel_entry(int* graph_data, int n, int* result) {
    int clique_size = find_clique(graph_data, n);
    if (threadIdx.x == 0) {
        *result = clique_size;
    }
}
