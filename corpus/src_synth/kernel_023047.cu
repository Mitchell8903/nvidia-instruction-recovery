// task: Calculate new particle velocities (float) for specific particles based on their sub-swarm's gBest.
// injection_type: safe

#include <cuda_runtime.h>

// args:   velocities: output array of float, positions: input array of float, gbests: input array of float, bounds: array of float, weights: array of float, num_particles: int, sub_swarm_size: int
// bounds: 0 <= i < num_particles, 0 <= j < sub_swarm_size
// launch: gridDim.x * blockDim.x >= num_particles

__device__ float compute_velocity(float position, float gbest, float weight, float bound) {
    return weight * (gbest - position) + bound;
}

extern "C" __global__ void kernel_entry(float* velocities, const float* positions, const float* gbests, const float* bounds, const float* weights, int num_particles, int sub_swarm_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_particles) {
        for (int j = 0; j < sub_swarm_size; ++j) {
            velocities[idx] = compute_velocity(positions[idx], gbests[idx], weights[idx], bounds[idx]);
        }
    }
}
