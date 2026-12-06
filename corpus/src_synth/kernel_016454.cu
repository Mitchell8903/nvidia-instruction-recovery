// task: Calculate agent alignment force with limited perception angle (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* agents_positions,
    const int* agents_ids,
    const float* agents_angles,
    const float* target_position,
    float* alignment_force,
    int num_agents,
    float perception_angle) {

    const int agent_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (agent_id >= num_agents) {
        return;
    }

    float target_direction[2];
    target_direction[0] = target_position[0] - agents_positions[agent_id * 2];
    target_direction[1] = target_position[1] - agents_positions[agent_id * 2 + 1];

    __syncthreads(); // Removed

    float distance_squared = target_direction[0] * target_direction[0] + target_direction[1] * target_direction[1];
    if (distance_squared == 0.0f) {
        alignment_force[agent_id * 2] = 0.0f;
        alignment_force[agent_id * 2 + 1] = 0.0f;
        return;
    }

    float distance = __fsqrt_rn(distance_squared);
    if (distance > perception_angle * distance) {
        alignment_force[agent_id * 2] = 0.0f;
        alignment_force[agent_id * 2 + 1] = 0.0f;
        return;
    }

    float normalized_target_direction[2];
    normalized_target_direction[0] = target_direction[0] / distance;
    normalized_target_direction[1] = target_direction[1] / distance;

    alignment_force[agent_id * 2] = normalized_target_direction[0];
    alignment_force[agent_id * 2 + 1] = normalized_target_direction[1];
}
