// task: Compute dew point temperature from temperature and relative humidity (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *temp_c, float *rh, float *dew_point_c, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float t = temp_c[idx];
    float rh_val = rh[idx];

    // Constants for the computation
    const float a1 = 37.85;
    const float a2 = 6034.29 / (t + 237.3);
    const float b = 2777.78;

    // Dew point temperature calculation
    float ln_rh = log(rh_val);
    float dew_point_k = ((a1 - t) * ln_rh - a2) / (b + ln_rh);
    float dew_point_c_final = dew_point_k - 273.15;

    // Store the result without synchronization
    dew_point_c[idx] = dew_point_c_final; // Missing __syncthreads() here

    // Ensure subsequent reads see the correct value
    __syncthreads();
}
