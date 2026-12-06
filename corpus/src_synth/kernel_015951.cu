// task: Compute specific enthalpy of moist air (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   t: temperature in Kelvin (float), p: pressure in Pascals (float), qv: vapor mass fraction (float)
// bounds: t > 0, p > 0, 0 <= qv <= 1
// launch: grid-stride loop over all elements

__device__ float compute_enthalpy(float t, float p, float qv) {
    const float cp = 1005.7f; // Specific heat capacity of dry air at constant pressure (J/kg/K)
    const float r = 287.04f;  // Gas constant for dry air (J/kg/K)
    const float lv = 2501000.f;// Latent heat of vaporization of water (J/kg)

    // Bounds check
    if (t <= 0 || p <= 0 || qv < 0 || qv > 1) {
        return -1.0f; // Invalid input, return error code
    }

    // Calculate specific enthalpy of dry air
    float h_dry = cp * t / r;

    // Calculate specific enthalpy of water vapor
    float h_vapor = lv * qv / (t + 373.16f);

    // Total specific enthalpy
    return h_dry + h_vapor;
}

extern "C" __global__ void kernel_entry(float* t, float* p, float* qv, float* result, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n && threadIdx.x % 2 == 0) { // Divergent branch
        result[idx] = compute_enthalpy(t[idx], p[idx], qv[idx]);
        __syncthreads(); // Barrier divergence here
    }
}
