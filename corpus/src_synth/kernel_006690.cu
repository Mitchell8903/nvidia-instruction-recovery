// task: Calculate total SPH internal energy (float, sum).
// injection_type: safe

// args:   data: pointer to float array of SPH particle properties (position, velocity, density, pressure), n: number of particles
// bounds: 0 <= i < n
// launch: grid stride loop, block size must be 1

#include <cuda_runtime.h>

__device__ float calculate_energy(float rho, float p) {
    return 0.5f * (rho - p); // Simplified SPH internal energy formula
}

extern "C" __global__ void kernel_entry(float* data, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float rho = data[i * 4 + 2];
    float p = data[i * 4 + 3];

    data[i * 4 + 0] = calculate_energy(rho, p); // Store energy in the first component
}
