// task: Graph Filtering: remove nodes by int degree threshold
// injection_type: safe

#include <cuda_runtime.h>

__device__ bool is_node_within_bounds(int node_id, int num_nodes) {
    return node_id >= 0 && node_id < num_nodes;
}

extern "C" __global__ void kernel_entry(char* degrees, char* mask, int num_nodes, int degree_threshold) {
    int node_id = blockIdx.x * blockDim.x + threadIdx.x;

    if (!is_node_within_bounds(node_id, num_nodes)) {
        return;
    }

    char node_degree = degrees[node_id];
    if (node_degree < degree_threshold) {
        mask[node_id] = 0;
    }
}
