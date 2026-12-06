// task: Betweenness centrality for specific nodes (float centrality)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src_ids: pointer to source node IDs, num_srcs: number of source nodes
// bounds: src_ids array is valid for [0, num_srcs-1]
// launch: grid-stride loop over all nodes

__device__ float calculate_betweenness(float* distances, int* predecessors, int node, int num_nodes) {
    float centrality = 0.0f;
    if (node != -1) {
        for (int i = 0; i < num_nodes; ++i) {
            if (predecessors[i] == node) {
                centrality += distances[i];
            }
        }
    }
    return centrality;
}

extern "C" __global__ void kernel_entry(float* distances, int* predecessors, int* src_ids, float* output, int num_nodes, int num_srcs) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_nodes) {
        float centrality = calculate_betweenness(distances, predecessors, src_ids[idx], num_nodes);
        // Injected WAW data race: non-atomic write without coordination
        output[idx] = centrality;  // Remove atomicAdd and idx check to introduce the race
    }
}
