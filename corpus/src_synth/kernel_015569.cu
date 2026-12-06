// task: Compute `float` atmospheric specific humidity saturation.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   t - temperature in Kelvin (char)
// bounds: t >= 273.15K
// launch: any positive grid/block size

__device__ float vapor_pressure(char t) {
    const float T0 = 273.15f;
    const float e0 = 6.1121f * exp((t - T0) * (17.671f / (t - 29.658f)));
    return e0;
}

__device__ float specific_humidity_saturation(char t) {
    return vapor_pressure(t) / (0.378 * vapor_pressure(t) + 1);
}

extern "C" __global__ void kernel_entry(const char* temperatures, float* humidities, int num_temps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= num_temps) { // Out-of-bounds write
        humidities[idx] = specific_humidity_saturation(temperatures[idx]);
    }
}
