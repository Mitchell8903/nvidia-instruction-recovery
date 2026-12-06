// task: Graph querying: listing nodes in a clique (int node_id)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   int node_id - ID of the node to query for its clique members.
// bounds: node_id is within the valid range of node IDs in the graph.
// launch: Kernel should be launched with at least one block and enough threads per block to cover all nodes.

extern "C" __global__ void kernel_entry(int* adj_matrix, int num_nodes, int node_id, int* clique_members) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_nodes) return;

    clique_members[tid] = adj_matrix[tid * num_nodes + node_id] == 1 ? 1 : 0; // Injected WAW race
}
