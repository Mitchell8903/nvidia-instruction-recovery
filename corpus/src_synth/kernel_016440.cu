// task: Find nearest neighbor agent for a specific subset of agents (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   query_agent: float[3] - The coordinates of the query agent
// bounds: n_agents > 0, grid_size > 0, max_n_neighbors > 0
// launch: 1 block per agent in subset, 256 threads per block

__device__ float distance(float x1, float y1, float z1, float x2, float y2, float z2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
}

extern "C" __global__ void kernel_entry(const float* agents, const float query_agent[3], int n_agents, float* distances, int* indices, int max_n_neighbors) {
    int agent_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (agent_idx >= n_agents) {
        return;
    }
    
    float best_distance = INFINITY;
    int best_index = -1;

    for (int i = 0; i < n_agents; ++i) {
        float d = distance(agents[3 * i], agents[3 * i + 1], agents[3 * i + 2], query_agent[0], query_agent[1], query_agent[2]);
        if (d < best_distance) {
            best_distance = d;
            best_index = i;
        }
    }

    // Removed __syncthreads() to introduce the race
    distances[agent_idx] = best_distance;  // WAR vulnerability
    indices[agent_idx] = best_index;
}
