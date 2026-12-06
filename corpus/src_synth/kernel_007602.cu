// task: Advance particle positions and reset accelerations (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* positions, float* velocities, float* accelerations, int num_particles, float delta_t) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_particles) return;

    // Advance particle position
    positions[idx] += velocities[idx] * delta_t;

    // Reset acceleration to zero
    accelerations[idx] = 0.0f;
}
