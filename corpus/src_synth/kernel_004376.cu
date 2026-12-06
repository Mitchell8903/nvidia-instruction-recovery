// task: Graph querying: finding nodes with high eigenvector centrality (float ec_value)
// injection_type: safe

#include <cuda_runtime.h>

// args:   ec_values: output array for eigenvector centralities, adjacency_matrix: input matrix, num_nodes: number of nodes in graph
// bounds: 0 <= ec_values[i] <= 1, 0 <= adjacency_matrix[i][j] <= 1, i, j < num_nodes
// launch: grid-stride loop with block size at least num_nodes / 256

extern "C" __global__ void kernel_entry(float* ec_values, const float* adjacency_matrix, int num_nodes) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_nodes) return;

    // Initialize eigenvector centrality
    ec_values[idx] = 1.0f / num_nodes;

    __syncthreads();

    // Perform the power iteration
    for (int iter = 0; iter < 10; ++iter) {
        float new_value = 0.0f;
        for (long long j = 0; j < num_nodes; ++j) {
            if (idx != j && adjacency_matrix[j * num_nodes + idx] > 0) {
                new_value += ec_values[j];
            }
        }
        ec_values[idx] = new_value / num_nodes;

        __syncthreads();
    }
}
