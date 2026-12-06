// task: Apply particle-hole boundary conditions (float3, remove particles, add new).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* particles, float* holes, char* flags, int num_particles, int num_holes) {
    int particle_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (particle_idx >= num_particles) return;

    int hole_idx = -1;
    for (int i = 0; i < num_holes; ++i) {
        if (flags[i] == 0) {
            hole_idx = i;
            break;
        }
    }

    if (hole_idx != -1) {
        flags[particle_idx] = 1;
        particles[particle_idx * 3] = holes[hole_idx * 3];
        particles[particle_idx * 3 + 1] = holes[hole_idx * 3 + 1];
        particles[particle_idx * 3 + 2] = holes[hole_idx * 3 + 2];
    } else {
        flags[particle_idx] = 0;
    }
}
