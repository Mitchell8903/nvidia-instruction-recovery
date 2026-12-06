// task: Calculate agent threat level from different predators (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pred_threats [array of predator threat levels], num_predators [number of predators], agent_pos [agent's position], agent_radius [agent's radius]
// bounds: pred_threats length is at least num_predators, agent_pos and agent_radius are valid floats
// launch: grid-stride loop over predators

__device__ float calculate_distance(float* agent_pos, float* predator_pos) {
    return sqrtf(powf(agent_pos[0] - predator_pos[0], 2.0f) + powf(agent_pos[1] - predator_pos[1], 2.0f));
}

extern "C" __global__ void kernel_entry(float* pred_threats, int num_predators, float* agent_pos, float agent_radius, float* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_predators) return;

    float predator_pos[2];
    predator_pos[0] = pred_threats[idx * 3];
    predator_pos[1] = pred_threats[idx * 3 + 1];

    float distance = calculate_distance(agent_pos, predator_pos);
    if (distance <= agent_radius) {
        output[idx] = pred_threats[idx * 3 + 2]; // Removed __syncthreads() here
    } else {
        output[idx] = 0.0f;
    }
}
