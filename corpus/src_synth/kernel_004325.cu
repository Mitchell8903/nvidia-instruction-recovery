// task: Graph querying: MST query (float total_weight)
// injection_type: safe

#include <cuda_runtime.h>

// args:   graph_data: Pointer to the graph data
// bounds: graph_data points to a valid array of floats where each float represents an edge weight in the graph
// launch: Grid size must be 1, block size must match the number of edges in the graph

__device__ float distance(float* graph_data, int index) {
    return graph_data[index];
}

extern "C" __global__ void kernel_entry(float* total_weight, float* graph_data, int num_edges) {
    *total_weight = 0.0f;
    for (int i = blockIdx.x; i < num_edges; i += gridDim.x) {
        if (i >= num_edges) break;
        *total_weight += distance(graph_data, i);
    }
}
