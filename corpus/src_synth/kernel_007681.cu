// task: Compute density and mark particles for re-gridding if density changes significantly (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* densities - output array of densities
// bounds: 0 <= idx < num_particles, where num_particles is a compile-time constant
// launch: gridDim.x * blockDim.x >= num_particles

__device__ void computeDensity(float& density, const float* positions, long long posIdx, int stride) {
    float pos = positions[posIdx];
    // Simplified distance metric for demonstration
    density += pos * pos;
}

extern "C" __global__ void kernel_entry(float* densities, const float* positions, int num_particles, float threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_particles) return;

    float oldDensity = densities[idx];
    float newDensity = 0.0f;
    computeDensity(newDensity, positions, idx, 1);

    // Mark for re-gridding if density changes significantly
    densities[idx] = (newDensity - oldDensity) > threshold ? -1.0f : newDensity;

    __syncthreads();
}
