// task: Graph querying: listing edges incident to a node (int edge_id)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   int edge_id - ID of the node for which to list incident edges
// bounds: 0 <= edge_id < num_nodes
// launch: block size must be at least num_edges_per_node

extern "C" __global__ void kernel_entry(int* edge_list, int* degrees, int num_nodes, int* output) {
    const int tid = threadIdx.x;
    const int node_id = blockIdx.x;

    if (node_id >= num_nodes) return;

    // Calculate the starting index for the current node
    const int start_idx = __ldg(degrees + node_id);
    const int end_idx = start_idx + __ldg(degrees + node_id + 1);

    // Bounds check to ensure we don't access out of bounds
    if (tid < end_idx - start_idx) {
        output[start_idx + tid] = edge_list[start_idx + tid];
    }
}
