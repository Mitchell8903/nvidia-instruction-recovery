// task: Count isolated vertices (int count)
// injection_type: safe

#include <cuda_runtime.h>

// args:   graph_ptr [pointer to int array representing the adjacency matrix of the graph], 
// bounds: The graph is represented as an adjacency matrix where graph[i][j] = 1 if there is an edge between vertex i and j, otherwise 0.
// launch: Grid size and block size can vary as long as they cover all vertices. Block size should be a power of 2 for efficiency.

extern "C" __global__ void kernel_entry(int* graph_ptr, int n_vertices, int* count) {
    __shared__ int shared_count;

    if (threadIdx.x == 0) {
        shared_count = 0;
    }
    __syncthreads();

    int vertex_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertex_id >= n_vertices) {
        return;
    }

    bool is_isolated = true;
    for (int i = 0; i < n_vertices; ++i) {
        if (graph_ptr[vertex_id * n_vertices + i] == 1) {
            is_isolated = false;
            break;
        }
    }

    if (is_isolated) {
        atomicAdd(&shared_count, 1);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        count[blockIdx.x] = shared_count;
    }
}
