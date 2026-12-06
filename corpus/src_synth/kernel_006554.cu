// task: Find the particle with maximum gravitational force exerted (float, single particle).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float calculate_gravitational_force(float mass1, float mass2, float distance) {
    const float G = 6.67430e-11f;
    return G * mass1 * mass2 / (distance * distance);
}

extern "C" __global__ void kernel_entry(const float* masses, const float* positions, int num_particles, float* max_force, int* max_index) {
    extern __shared__ float shared_forces[];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= num_particles) return;

    float force = calculate_gravitational_force(masses[idx], masses[0], positions[idx] - positions[0]);
    shared_forces[threadIdx.x] = force;

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && threadIdx.x + s < num_particles) {
            float other_force = shared_forces[threadIdx.x + s];
            if (other_force > force) {
                force = other_force;
                idx = threadIdx.x + s;
            }
        }
    }

    if (threadIdx.x == 0) {
        *max_force = force;
        *max_index = idx;
    }
}
