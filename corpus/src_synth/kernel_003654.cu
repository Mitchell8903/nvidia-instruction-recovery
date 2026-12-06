// task: DFS exploring connected components in parallel (int component IDs)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   graph_edges - pointer to edge list, each element is an int representing a node ID
// bounds: grid size and block size must be powers of 2, grid size >= number of nodes / 32, block size >= 32
// launch: one block per node

extern "C" __global__ void kernel_entry(int* graph_edges, int* component_ids, int num_nodes) {
    const int node_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (node_id >= num_nodes) return;

    __shared__ bool visited[32];
    visited[threadIdx.x] = false;
    __syncthreads();

    while (!visited[threadIdx.x]) {
        visited[threadIdx.x] = true;
        
        int edge_index = node_id * 2; // Assuming each node has at most two outgoing edges
        if (edge_index < num_nodes * 2 && graph_edges[edge_index] != -1) {
            int neighbor_id = graph_edges[edge_index];
            if (!visited[neighbor_id]) {
                component_ids[node_id] = component_ids[neighbor_id];
                break;
            }
        }

        edge_index++; // Shift index by +1
        if (edge_index < num_nodes * 2 && graph_edges[edge_index] != -1) { // Shift index by +1
            int neighbor_id = graph_edges[edge_index]; // Shift index by +1
            if (!visited[neighbor_id]) {
                component_ids[node_id] = component_ids[neighbor_id];
                break;
            }
        }

        __syncthreads();
    }
}
