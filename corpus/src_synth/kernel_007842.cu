// task: Calculate pressure and store to `float` texture memory
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float calculatePressure(float density, float temperature) {
    return 0.5f * density * temperature; // Simplified pressure calculation
}

extern "C" __global__ void kernel_entry(float* pressures, float* densities, float* temperatures, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(size)) {
        float density = densities[idx];
        float temperature = temperatures[idx];
        float pressure = calculatePressure(density, temperature);
        pressures[idx] = pressure; // Non-atomic write
    }
}
