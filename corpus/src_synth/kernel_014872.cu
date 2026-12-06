// task: Sample particle momenta from a Boltzmann distribution (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   nPart - number of particles
// bounds: nPart > 0
// launch: grid-stride loop, block size multiple of warp size

__device__ float nextRandom(float seed) {
    return fmod(seed * 134775813.0f + 1.0f, 2147483647.0f) / 2147483647.0f;
}

__device__ float boltzmann(float momenta, float temperature) {
    return (1.0f / sqrt(2.0f * M_PI * temperature)) * exp(-momenta * momenta / (2.0f * temperature));
}

extern "C" __global__ void kernel_entry(float* moments, float* seeds, float temperature, int nPart) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nPart) return;

    float seed = seeds[idx];
    float momenta = sqrt(-2.0f * log(nextRandom(seed)));
    // Remove the guard that serializes writes
    moments[idx] = boltzmann(momenta, temperature); // WAW data race here
}
