// task: Initialize particle positions (float2) for 2D problems using grouped random numbers.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   n_particles: number of particles to initialize
// bounds: n_particles > 0, grid and block dimensions positive
// launch: at least one thread per particle

__device__ float2 gen_random_float2(float seed) {
    return make_float2(
        __sinf(seed * 123.456f + 789.012f),
        __cosf(seed * 234.567f + 345.678f)
    );
}

extern "C" __global__ void kernel_entry(int n_particles, float seed_offset, float2* positions) {
    int particle_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (particle_id <= n_particles) { // Out-of-bounds read
        float seed = seed_offset + particle_id * 1.0f;
        positions[particle_id] = gen_random_float2(seed);
    }
}
