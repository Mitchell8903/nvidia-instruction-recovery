// task: Apply NS model for a road network with varying number of lanes (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* distances,       // [in] Distance matrix for road network
    int* lanes_per_node,   // [in] Number of lanes per node
    float* result,         // [out] Resultant values
    int num_nodes          // [in] Number of nodes in the network
) {
    const int node_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (node_id >= num_nodes) return;

    float sum_distances = 0.0f;
    for (int i = 0; i < num_nodes; ++i) {
        if (distances[node_id * num_nodes + i] > 0.0f) {
            result[node_id] += distances[node_id * num_nodes + i]; // WAW race here
        }
    }

    result[node_id] /= lanes_per_node[node_id];
}
