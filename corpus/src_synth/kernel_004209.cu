// task: Topological Sort phase: next node selection (int node_id)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   node_id [input]: current node ID to select the next node from
// bounds: node_id is within valid range of nodes in the graph
// launch: one thread per node

__device__ int select_next_node(int *in_degree, int *out_edges, int num_nodes) {
    int selected_node = -1;
    int min_in_degree = num_nodes;

    for (int i = 0; i < num_nodes; ++i) {
        if (in_degree[i] == 0 && out_edges[i] != -1) {
            if (in_degree[i] < min_in_degree) {
                selected_node = i;
                min_in_degree = in_degree[i];
            }
        }
    }

    return selected_node;
}

extern "C" __global__ void kernel_entry(int *in_degree, int *out_edges, int *next_nodes, int num_nodes) {
    int node_id = blockIdx.x * blockDim.x + threadIdx.x;

    if (node_id < num_nodes) {
        if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
        next_nodes[node_id] = select_next_node(in_degree, out_edges, num_nodes);
    }
}
