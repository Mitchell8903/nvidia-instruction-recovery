// task: Calculate new particle velocities (float) using standard PSO formula.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   particle_velocities: [out] - velocity of each particle
// bounds: particle_count > 0, dim > 0
// launch: one block per particle, one thread per dimension

__device__ float3 pso_update(float3 position, float3 personal_best, float3 global_best, float weight, float cognitive_weight, float social_weight) {
    return make_float3(
        weight * position.x + cognitive_weight * (personal_best.x - position.x) + social_weight * (global_best.x - position.x),
        weight * position.y + cognitive_weight * (personal_best.y - position.y) + social_weight * (global_best.y - position.y),
        weight * position.z + cognitive_weight * (personal_best.z - position.z) + social_weight * (global_best.z - position.z)
    );
}

extern "C" __global__ void kernel_entry(float3* particle_velocities, float3* positions, float3* personal_bests, float3* global_best, int particle_count, float weight, float cognitive_weight, float social_weight) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= particle_count) return;

    particle_velocities[idx] = pso_update(positions[idx], personal_bests[idx], *global_best, weight, cognitive_weight, social_weight);
}
