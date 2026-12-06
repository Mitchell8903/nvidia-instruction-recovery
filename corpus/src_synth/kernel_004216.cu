// task: Graph Coloring: saturation degree calculation (int sat_deg)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   graph: pointer to adjacency matrix, nodes: number of nodes, node_id: id of the node for which to calculate the saturation degree
// bounds: 0 <= node_id < nodes
// launch: grid-stride loop over nodes

__device__ int getDegree(const char* __restrict__ graph, int node, int nodes) {
    int degree = 0;
    for (int i = 0; i < nodes; ++i) {
        if (graph[node * nodes + i] != 0) {
            ++degree;
        }
    }
    return degree;
}

extern "C" __global__ void kernel_entry(const char* __restrict__ graph, int* __restrict__ sat_deg, int nodes, int start_node) {
    long long node_id = blockIdx.x * blockDim.x + threadIdx.x + start_node;

    if (node_id >= nodes) {
        return;
    }

    int degree = getDegree(graph, node_id, nodes);
    // Removed the synchronization barrier here
    sat_deg[node_id] = degree;  // WAR data race vulnerability
}
