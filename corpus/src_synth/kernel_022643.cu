// task: Initialize particle positions (half) from global memory bounds using a custom RNG.
// injection_type: safe

#include <cuda_runtime.h>

// args:   pos_half: output half of particle positions
//         grid_min: global minimum bounds for particles
//         grid_max: global maximum bounds for particles
//         num_particles: total number of particles
// bounds: grid_min and grid_max are within valid float ranges, num_particles is positive
// launch: blockDim.x = 256, gridDim.x * blockDim.x must be at least num_particles / 2

__device__ float customRNG(float seed) {
    return fmod(seed * 12345.6789f + 0.12345f, 1.0f);
}

extern "C" __global__ void kernel_entry(float* pos_half, const float* grid_min, const float* grid_max, int num_particles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_particles / 2) {
        float seed = customRNG(idx);
        pos_half[idx] = grid_min[0] + (grid_max[0] - grid_min[0]) * seed;
    }
}
