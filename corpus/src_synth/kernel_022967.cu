// task: Update particle positions (half) by adding velocities and applying out-of-place clamping.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   particles - array of particle positions to be updated
//         velocities - array of particle velocities
//         clamp_min - minimum value for position clamping
//         clamp_max - maximum value for position clamping
// bounds: particles and velocities must have the same size, >= 1 element
// launch: grid stride loop over particles

__device__ __forceinline__ float clamp(float x, float min_val, float max_val) {
    return fminf(fmaxf(x, min_val), max_val);
}

extern "C" __global__ void kernel_entry(float *particles, const float *velocities, float clamp_min, float clamp_max) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Update particle position
    particles[idx] += velocities[idx];

    // Remove the if guard to cause a WAW race
    // particles[idx] = clamp(particles[idx], clamp_min, clamp_max);

    __syncthreads();
}
