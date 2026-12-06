// task: Graph querying: Betweenness Centrality query for specific node (float bc_value)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float *bc_values - output array for betweenness centrality values, int N - number of nodes, const char *adj_matrix - adjacency matrix, int E - number of edges
// bounds: N > 0, E >= 0, adj_matrix is a square matrix of size N*N where each element represents an edge weight (0 if no edge)
// launch: grid-stride loop over all nodes; block size must be at least N

__device__ float update_bc(float old_bc, float new_bc) {
    return fmaxf(old_bc, new_bc);
}

extern "C" __global__ void kernel_entry(float *bc_values, int N, const char *adj_matrix, int E) {
    long long node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= N) return;

    bc_values[node] = 0.0f;

    // Perform betweenness centrality calculation for the given node
    // This is a simplified example; actual implementation may vary based on specific requirements
    for (int edge = 0; edge < E; ++edge) {
        if ((adj_matrix[edge * N + node] != 0) && (adj_matrix[node * N + edge] != 0)) {
            float bc_contribution = adj_matrix[edge * N + node] * adj_matrix[node * N + edge];
            atomicAdd(&bc_values[node], bc_contribution);
        }
    }

    // Removed __syncthreads() to introduce RAW race
}
