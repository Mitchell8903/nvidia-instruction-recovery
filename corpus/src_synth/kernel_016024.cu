// task: Calculate relative humidity from specific humidity and temperature (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   sp: specific humidity in kg/kg, t: temperature in Celsius
// bounds: sp > 0, t is valid for relative humidity calculation
// launch: block size must be 1x1x1

__device__ float calculate_saturation_vapor_pressure(float t) {
    return 6.1078 * exp((7.5 * t) / (237.3 + t));
}

extern "C" __global__ void kernel_entry(const float* sp, const float* t, float* rh, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float saturation_vapor_pressure = calculate_saturation_vapor_pressure(t[idx]);
    float vapor_pressure = sp[idx] * saturation_vapor_pressure / 0.622;
    rh[idx] = vapor_pressure / saturation_vapor_pressure * 100.0f;

    // Inject out-of-bounds write
    rh[idx + 1] = vapor_pressure / saturation_vapor_pressure * 100.0f; // Shift index by +1

    __syncthreads();
}
