// task: Evaluate density from pressure and temperature (ideal gas, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* pressures, float* temperatures, float* densities, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    float pressure = pressures[idx];
    float temperature = temperatures[idx];

    // Ideal gas law: PV = nRT => density = pressure / (temperature * R)
    const float R = 8.314462618F; // Universal gas constant in J/(mol·K)
    densities[idx] = pressure / (temperature * R); // Plain non-atomic write instead of atomic operation
}
