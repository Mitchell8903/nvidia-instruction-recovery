// task: Evaluate polynomial function (y = a_0 + a_1*x + a_2*x^2) for float data.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x - input value, a0 - coefficient of x^0, a1 - coefficient of x^1, a2 - coefficient of x^2
// bounds: None
// launch: Grid-stride loop with varying block sizes is allowed.

extern "C" __global__ void kernel_entry(float *x, float *y, const float a0, const float a1, const float a2) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    y[idx] = a0 + a1 * x[idx] + a2 * x[idx] * x[idx]; // Removed __syncthreads()
}
