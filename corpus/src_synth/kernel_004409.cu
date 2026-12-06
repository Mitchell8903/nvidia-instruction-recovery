// task: Graph querying: checking if a specific node exists (bool node_exists)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   graph_nodes: pointer to node data, node_count: total number of nodes, target_node: the node to check for existence
// bounds: graph_nodes is a valid pointer to an array of at least node_count elements, target_node is within the range [0, node_count)
// launch: any positive grid and block size

extern "C" __global__ void kernel_entry(char* graph_nodes, int node_count, int target_node) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(node_count)) { // Change to allow one past the end
        char current_node = graph_nodes[idx]; // Shift index by +1
        __syncthreads();
        if (current_node == target_node) {
            graph_nodes[node_count] = 1; // Mark the result in a shared or global location
        } else {
            graph_nodes[node_count] = 0; // Mark the result in a shared or global location
        }
    }
}
