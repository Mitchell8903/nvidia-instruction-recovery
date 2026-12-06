// task: Calculate desirability for paths avoiding specific blocked nodes (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   desirability: output array of floats
//         graph_size: number of nodes in the graph (int)
//         blocked_nodes: array of indices of blocked nodes (char)
// bounds: 0 <= node_id < graph_size for valid nodes
// launch: gridDim.x * blockDim.x >= graph_size

__device__ float calculateDesirability(int node_id, char* blocked_nodes) {
    if (node_id == -1 || blocked_nodes[node_id] != 0) {
        return 0.0f;
    }
    // Placeholder for distance and weight calculations
    return 1.0f / (node_id + 1);
}

extern "C" __global__ void kernel_entry(float* desirability, int graph_size, char* blocked_nodes) {
    int node_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_id >= graph_size) {
        return;
    }
    float value = calculateDesirability(node_id, blocked_nodes);
    desirability[node_id] = value;  // Remove __syncthreads() before this line
}
