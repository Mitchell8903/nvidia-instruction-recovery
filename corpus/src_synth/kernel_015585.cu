// task: Evaluate atmospheric longwave `float` heating rates due to clouds.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   temperature: input float array of temperatures [K]
//         cloud_fraction: input float array of cloud fractions [0,1]
//         heating_rate: output float array of heating rates [W/m^2]
// bounds: temperature[i], cloud_fraction[i] are valid for all i
// launch: N threads per block, M blocks

__device__ float longwave_heating(float temperature) {
    // Simplified longwave heating rate formula
    return 5.67e-8 * temperature * temperature * temperature;
}

extern "C" __global__ void kernel_entry(float* temperature, float* cloud_fraction, float* heating_rate, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    // Bounds check
    if (temperature[idx] < 0 || temperature[idx] > 350 ||
        cloud_fraction[idx] < 0 || cloud_fraction[idx] > 1) {
        heating_rate[idx] = 0;
        return;
    }

    float effective_temperature = temperature[idx];
    if (cloud_fraction[idx] > 0) {
        effective_temperature += cloud_fraction[idx] * 20; // Simple model for cloud effect
    }

    // Out-of-bounds write vulnerability
    heating_rate[idx + 1] = longwave_heating(effective_temperature); // Shifted by +1
}
