// task: Batched BFS level update for int nodes on multiple graphs
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* __restrict__ distances,
                                        const int* __restrict__ adjacency_lists,
                                        const char* __restrict__ adjacency_masks,
                                        int num_nodes,
                                        int num_edges,
                                        int num_graphs) {
    long long node_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_id >= static_cast<long long>(num_nodes)) return;

    for (int graph_id = 0; graph_id < num_graphs; ++graph_id) {
        const int* adjacency_list = &adjacency_lists[graph_id * num_edges];
        const char* adjacency_mask = &adjacency_masks[graph_id * num_edges];

        if (!adjacency_mask[node_id]) continue;

        for (int edge_id = 0; edge_id < num_edges / num_graphs; ++edge_id) {
            int neighbor_id = adjacency_list[edge_id];
            if (neighbor_id >= num_nodes || !adjacency_mask[neighbor_id]) continue;

            distances[graph_id * num_nodes + neighbor_id] = distances[graph_id * num_nodes + node_id] + 1;
        }
    }
}
