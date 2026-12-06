// task: Evaluate Henyey-Greenstein phase function (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *result, const float g, const int n) {
    // args:   result - output array, g - Henyey-Greenstein parameter, n - number of points to evaluate
    // bounds: g in [-1.0, 1.0], n > 0
    // launch: grid-stride loop, single block

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float cos_theta = __sinf(idx * 3.14159265f / n); // Simulating theta values from 0 to pi
        float phase = (1.0f - g * g) / pow(1.0f + g * g - 2.0f * g * cos_theta, 1.5f);
        result[idx] = phase; // Removed __syncthreads() here
    }
}
