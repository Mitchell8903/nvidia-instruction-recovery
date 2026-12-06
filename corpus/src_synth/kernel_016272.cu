// task: Simulate agent foraging behavior towards nearest food source (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   agents: pointer to agent positions, foods: pointer to food positions, num_agents: number of agents, num_foods: number of food sources
// bounds: num_agents > 0, num_foods > 0
// launch: gridDim.x = (num_agents + blockDim.x - 1) / blockDim.x, blockDim.x >= 1

__device__ float distance(float ax, float ay, float bx, float by) {
    return sqrtf((ax - bx) * (ax - bx) + (ay - by) * (ay - by));
}

extern "C" __global__ void kernel_entry(float* agents, float* foods, int num_agents, int num_foods) {
    long long agent_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (agent_idx >= num_agents) return;

    float ax = agents[2 * agent_idx];
    float ay = agents[2 * agent_idx + 1];

    float min_dist = INFINITY;
    int nearest_food = -1;

    for (int food_idx = 0; food_idx < num_foods; ++food_idx) {
        float fx = foods[2 * food_idx];
        float fy = foods[2 * food_idx + 1];
        float dist = distance(ax, ay, fx, fy);
        if (dist < min_dist) {
            min_dist = dist;
            nearest_food = food_idx;
        }
    }

    // Update agent position towards the nearest food
    agents[2 * agent_idx] += (foods[2 * nearest_food] - ax) / 10.0f; // Out-of-bounds write: foods[num_foods*2]
    agents[2 * agent_idx + 1] += (foods[2 * nearest_food + 1] - ay) / 10.0f;
}
