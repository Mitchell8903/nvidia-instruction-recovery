// task: Graph querying: weighted degree for a specific node (float weighted_degree)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   node_id: int - ID of the node to query
// bounds: node_id is within [0, num_nodes)
// launch: 1 block with size equal to num_neighbors(node_id)

__device__ float calculate_weighted_degree(int node_id, const float* weights, const int* neighbors, int neighbor_count) {
    float degree = 0.0f;
    for (int i = 0; i < neighbor_count; ++i) {
        degree += weights[i];
    }
    return degree;
}

extern "C" __global__ void kernel_entry(int node_id, const float* weights, const int* neighbors, int num_neighbors, float* result) {
    if (threadIdx.x >= num_neighbors) {
        return;
    }

    int neighbor_index = threadIdx.x;
    int neighbor_id = neighbors[neighbor_index];
    if (neighbor_id == node_id) {
        atomicAdd(result + node_id, weights[neighbor_index]); // OOB WRITE: result[node_id] -> result[num_neighbors]
    }
}
