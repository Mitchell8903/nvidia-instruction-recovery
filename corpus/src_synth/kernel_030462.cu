// task: PIC velocity filtering for particles (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   particles: input/output array of particle velocities
// bounds: particles is a 2D array with shape [num_particles, 3]
// launch: (num_particles/threads_per_block + 1) * threads_per_block

__device__ float clamp(float value, float min_val, float max_val) {
    return fmaxf(fminf(value, max_val), min_val);
}

extern "C" __global__ void kernel_entry(float* particles, int num_particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) {
        return;
    }

    // Apply a simple velocity filter
    for (int i = 0; i < 3; ++i) {
        particles[idx * 3 + i] = clamp(particles[idx * 3 + i], -1.0f, 1.0f); // Removed the atomic operation
    }
}
