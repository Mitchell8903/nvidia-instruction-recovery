// task: Apply a constant force to specific particles (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* particles, float force, int num_particles, int* apply_force_mask) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    if (apply_force_mask[idx]) {
        particles[idx] = force; // Removed atomicAdd and replaced with non-atomic write
    }
}
