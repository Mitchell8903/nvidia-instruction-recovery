// task: Evaluate agent behavior tree node (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   behavior_node_id: int - ID of the behavior node to evaluate
// bounds: 0 <= behavior_node_id < total_nodes
// launch: 1 block, total_nodes threads

__device__ float evaluate_behavior_node(int behavior_node_id) {
    // Dummy implementation; replace with actual logic
    return (float)behavior_node_id * 0.5f;
}

extern "C" __global__ void kernel_entry(int* out_results, int total_nodes) {
    int node_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_id < total_nodes) {
        float result = evaluate_behavior_node(node_id);
        out_results[node_id] = static_cast<int>(result); // Removed __syncthreads()
    }
}
