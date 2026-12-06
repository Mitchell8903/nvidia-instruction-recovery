// task: Graph querying: connected component query (int component_id)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   graph_nodes: pointer to the array of node data (each node is an int)
// bounds: graph_nodes is a valid pointer and has at least num_nodes elements
// launch: any grid/block configuration that fits within the available resources

__device__ bool is_valid_node(int node, int num_nodes) {
    return node >= 0 && node < num_nodes;
}

extern "C" __global__ void kernel_entry(const int* graph_nodes, int num_nodes, int component_id, int* result) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;

    if (!is_valid_node(node, num_nodes)) {
        return;
    }

    // Remove the synchronization barrier
    // __syncthreads();

    if (graph_nodes[node] == component_id) {
        result[node] = 1;
    } else {
        result[node] = 0;
    }
}
