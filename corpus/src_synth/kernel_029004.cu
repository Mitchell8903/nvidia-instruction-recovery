// task: Find critical path in directed acyclic graph (DAG) (float, topological sort, longest path)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input_graph, int num_nodes) {
    const int node_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (node_id >= num_nodes) return;

    // Initialize distance from source to self as 0
    float max_distance = node_id == 0 ? 0.0f : -1.0e38f;

    for (int neighbor_id = 0; neighbor_id <= num_nodes; ++neighbor_id) { // Out-of-bounds read here
        if (input_graph[node_id * num_nodes + neighbor_id] != 0) {
            max_distance = fmax(max_distance, input_graph[node_id * num_nodes + neighbor_id]);
        }
    }

    // Store the maximum distance for this node
    input_graph[node_id * num_nodes + node_id] = max_distance;
}
