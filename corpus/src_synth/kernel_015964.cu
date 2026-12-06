// task: Calculate specific heat capacity of moist air (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define R 287.058f // Specific gas constant for dry air [J/kg·K]
#define M 18.01534f / 28.9644f // Mole fraction of water vapor in moist air

__device__ float specificHeatCapacity(float temperature) {
    const float T0 = 273.15f; // Standard temperature [K]
    const float cp_dry_air = 1004.686f; // Specific heat capacity of dry air at constant pressure [J/kg·K]
    const float cp_water_vapor = 1846.152f; // Specific heat capacity of water vapor at constant pressure [J/kg·K]

    if (temperature <= T0) {
        return 0.0f; // Invalid temperature
    }

    float cp_mixture = cp_dry_air * (1 + M / R * (cp_water_vapor - cp_dry_air) / (temperature - T0));
    return cp_mixture;
}

extern "C" __global__ void kernel_entry(float* temperatures, float* cpc, int n) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        cpc[index] = specificHeatCapacity(temperatures[index]);
    }
}
