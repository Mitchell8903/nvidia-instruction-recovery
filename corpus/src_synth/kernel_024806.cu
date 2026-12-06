// task: Compute Durbin-Watson statistic components for autocorrelation of residuals (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   y: input residuals array, n: number of elements in y
// bounds: n > 0
// launch: grid-stride loop, linear index required

extern "C" __global__ void kernel_entry(float* y, float* out, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n - 1) return;

    const float yi = y[idx];
    const float yi1 = y[idx + 1];
    const float term1 = yi * yi;
    const float term2 = yi * yi1; // Removed __syncthreads() here

    out[idx] = term1;
    out[idx + n] = term2; // Moved write before read
}
