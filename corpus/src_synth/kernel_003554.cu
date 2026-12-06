// task: BFS next frontier construction with atomic adds (int node IDs)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   g_nodes: pointer to graph nodes (array of int)
//        n_nodes: number of nodes in the graph (int)
//        frontiers: array of two pointers to current and next frontiers (char*)
//        frontier_size: size of each frontier (int)
// bounds: 0 <= node_id < n_nodes for all nodes
// launch: gridDim.x * blockDim.x >= frontier_size
extern "C" __global__ void kernel_entry(const int* g_nodes, const int n_nodes, char** frontiers, const int frontier_size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < frontier_size) {
        int node_id = *(int*)(frontiers[0] + index);
        for (int i = 0; i < g_nodes[node_id]; ++i) {
            int neighbor_id = g_nodes[node_id + i + 1];
            if (neighbor_id >= n_nodes) continue;
            atomicAdd((int*)(frontiers[1] + neighbor_id), 1); // Removed __syncthreads()
        }
    }
}
