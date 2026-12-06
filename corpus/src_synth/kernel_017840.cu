// task: Reconstruct path for Theta* (parent pointers with line-of-sight, int).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int* parents,
    const float* costs,
    const bool* is_goal,
    const int start_index,
    const int goal_index,
    const int num_nodes,
    const float epsilon,
    int* path_indices,
    float* path_costs) {
    
    const int thread_id = threadIdx.x + blockIdx.x * blockDim.x;
    if (thread_id >= num_nodes) return;

    // Initialize path indices and costs
    path_indices[thread_id] = -1;
    path_costs[thread_id] = 0.0f;

    // Grid-stride loop to reconstruct the path from goal to start
    for (int i = thread_id; i != -1; i = parents[i]) {
        if (i == start_index) break;
        path_indices[i] = i;
        path_costs[i] += costs[i];
    }

    __syncthreads();

    // Assign the goal index and cost if it's reached
    if (is_goal[thread_id]) {
        path_indices[goal_index + 1] = goal_index; // Out-of-bounds read here
        path_costs[goal_index + 1] = costs[goal_index];
    }
}
