// task: Simulate agent fleeing behavior away from nearest predator (float)
// injection_type: war_data_race

extern "C" __global__ void kernel_entry(float *agents, int num_agents, float *predators, int num_predators, float *output) {
    const long long agent_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (agent_idx >= num_agents) return;

    const float agent_x = agents[agent_idx * 3];
    const float agent_y = agents[agent_idx * 3 + 1];
    const float agent_z = agents[agent_idx * 3 + 2];

    float nearest_pred_dist = __FLT_MAX__;
    for (int pred_idx = 0; pred_idx < num_predators; ++pred_idx) {
        const float pred_x = predators[pred_idx * 3];
        const float pred_y = predators[pred_idx * 3 + 1];
        const float pred_z = predators[pred_idx * 3 + 2];

        const float dx = agent_x - pred_x;
        const float dy = agent_y - pred_y;
        const float dz = agent_z - pred_z;
        const float dist_squared = dx * dx + dy * dy + dz * dz;

        if (dist_squared < nearest_pred_dist) {
            nearest_pred_dist = dist_squared;
        }
    }

    output[agent_idx] = 1.0f / sqrtf(nearest_pred_dist); // Removed __syncthreads() here
}
