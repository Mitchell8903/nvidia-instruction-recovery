// task: Average degree calculation using float accumulation
// injection_type: raw_data_race

// args:   edge_list: Pointer to edge list, n_nodes: Number of nodes, n_edges: Number of edges
// bounds: n_nodes > 0, n_edges >= 0, edge_list[i] is a valid node index for all i < n_edges
// launch: One block per node with blockDim.x = 1 and gridDim.x = n_nodes

#include <cuda_runtime.h>

__device__ float calculate_average_degree(int* edge_list, int node_id, int n_edges) {
    int degree = 0;
    for (int i = 0; i < n_edges; ++i) {
        if (edge_list[i] == node_id) {
            ++degree;
        }
    }
    return degree;
}

extern "C" __global__ void kernel_entry(float* output, int* edge_list, int n_nodes, int n_edges) {
    int node_id = blockIdx.x;
    if (node_id >= n_nodes) {
        return;
    }

    float avg_degree = calculate_average_degree(edge_list, node_id, n_edges);
    atomicAdd(output, avg_degree); // Removed __syncthreads()
}
