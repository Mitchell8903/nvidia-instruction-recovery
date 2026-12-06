// task: Calculate density from pressure and temperature using ideal gas law (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   p - float, pressure
// bounds: p >= 0, t >= 0
// launch: N threads per block, M blocks

__device__ float calculate_density(float p, float t) {
    const float R = 8.314f; // Ideal gas constant in J/(mol·K)
    return p * R / (t + 273.15f); // Convert temperature to Kelvin
}

extern "C" __global__ void kernel_entry(float* densities, float* pressures, float* temperatures, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Out-of-bounds write vulnerability
        densities[idx] = calculate_density(pressures[idx], temperatures[idx]);
    }
}
