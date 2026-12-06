// task: Resolve agent-environment collisions with restitution (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float clamp(float value, float minVal, float maxVal) {
    return fminf(fmaxf(value, minVal), maxVal);
}

extern "C" __global__ void kernel_entry(
    const float* agent_positions,  // [num_agents]
    const float* env_positions,   // [num_envs]
    const float* restitution_coeffs, // [num_agents]
    float* out_collisions,        // [num_agents]
    int num_agents,
    int num_envs) {
    
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_agents) return;

    float agent_pos = agent_positions[idx];
    float restitution = restitution_coeffs[idx];

    for (int j = 0; j < num_envs; ++j) {
        float env_pos = env_positions[j];
        float distance = abs(agent_pos - env_pos);
        if (distance > 0.0f) {
            out_collisions[idx] += restitution * (1.0f / distance);
        }
    }

    out_collisions[idx] = clamp(out_collisions[idx], 0.0f, 1.0f); // Removed __syncthreads()
}
