// task: Calculate pressure for a compressible fluid (float, equation of state `P(rho, T)`)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   rho: density of the fluid, in kg/m^3 (input)
//         T: temperature of the fluid, in Kelvin (input)
//         P: pressure calculated by the equation of state (output)
// bounds: rho >= 0, T >= 0
// launch: 1D grid of blocks, each block processes one element

__device__ float calculatePressure(float rho, float T) {
    // Placeholder for equation of state calculation
    return rho * T; // Example equation of state P = rho * T
}

extern "C" __global__ void kernel_entry(const float* densities, const float* temperatures, float* pressures, int numElements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numElements) return;

    float rho = densities[idx];
    float T = temperatures[idx];

    pressures[idx] = calculatePressure(rho, T);
}
