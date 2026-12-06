// task: Find neighbors within fixed radius for RRT* (k-d tree, float).
// injection_type: waw_data_race

// args:   tree_nodes: Pointer to array of nodes in k-d tree, node_count: Total number of nodes, radius: Radius for finding neighbors, result_indices: Output array for indices of neighbors, result_count: Output count of neighbors
// bounds: node_count > 0, radius >= 0
// launch: grid-stride loop over all nodes

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* tree_nodes, int node_count, float radius, int* result_indices, int* result_count) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= node_count) return;

    float query_node[3];
    query_node[0] = tree_nodes[global_id * 6];
    query_node[1] = tree_nodes[global_id * 6 + 1];
    query_node[2] = tree_nodes[global_id * 6 + 2];

    int count = 0;
    for (int i = 0; i < node_count; ++i) {
        if (i == global_id) continue;

        float distance_squared = 0.0f;
        for (int d = 0; d < 3; ++d) {
            float diff = query_node[d] - tree_nodes[i * 6 + d];
            distance_squared += diff * diff;
        }

        if (distance_squared <= radius * radius) {
            result_indices[global_id * node_count + count] = i; // WAW race: multiple threads write to the same address
            count++;
        }
    }

    result_count[global_id] = count;
}
