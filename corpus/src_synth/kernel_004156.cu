// task: Compact graph by removing isolated vertices (int node_map)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* adjacency_matrix, int* node_map, int num_nodes) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_nodes) return;

    int in_degree = 0, out_degree = 0;

    for (int i = 0; i <= num_nodes; ++i) { // OUT-OF-BOUNDS READ: Change "<" to "<="
        if (adjacency_matrix[idx * num_nodes + i] != -1) ++in_degree;
        if (adjacency_matrix[i * num_nodes + idx] != -1) ++out_degree;
    }

    if (in_degree == 0 && out_degree == 0) {
        node_map[idx] = -1; // Mark isolated vertex as removed
    }
}
