// task: Compute adjacency matrix from graph edge list (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   edges: Pointer to edge list of size N, where each element is a 2-tuple representing an edge.
//         adj_matrix: Output adjacency matrix of size MxM, initialized to 0 before calling this kernel.
//         N: Number of edges in the graph.
//         M: Number of vertices in the graph.
// bounds: N >= 0, M > 0
// launch: Grid stride loop over edges
extern "C" __global__ void kernel_entry(int* edges, int* adj_matrix, long long N, int M) {
    const long long edge_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (edge_id < N) {
        const int u = edges[edge_id * 2];
        const int v = edges[edge_id * 2 + 1];
        if (u >= 0 && u < M && v >= 0 && v < M) {
            adj_matrix[u * M + v] = 1;
            if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
                __syncthreads();
            }
            adj_matrix[v * M + u] = 1; // For undirected graph
        }
    }
}
