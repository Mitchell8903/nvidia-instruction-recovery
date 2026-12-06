// task: Calculate atmospheric specific humidity from `float` temperature and relative humidity.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float *t - temperature in Celsius
// bounds: t is a valid pointer to at least N elements
// launch: grid-stride loop, N=gridDim.x*blockDim.x

__device__ float calculate_specific_humidity(float T, float RH) {
    const float c1 = 6.112f; // hPa
    const float c2 = 17.27f;
    const float c3 = 237.7f;
    const float c4 = 0.009006f;

    if (T <= -273.15f) return 0.0f; // Absolute zero

    float es = c1 * exp(c2 * T / (c3 + T));
    float e = RH * es;
    float p = es / (1.0f - RH);
    float qv = (e / p) * 621.95f;

    return qv;
}

extern "C" __global__ void kernel_entry(float *t, float *rh, float *qh, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Barrier divergence
        qh[idx] = calculate_specific_humidity(t[idx], rh[idx]);
    }
}
