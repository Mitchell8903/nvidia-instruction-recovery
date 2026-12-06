// task: Simpson's 1/3 Rule for fixed-point (int8) UDF lookup (f(x)) from global memory, accumulating in float
// injection_type: safe

// args:   f: pointer to int8 function values; x: pointer to float input values; result: pointer to accumulate results in; n: number of intervals
// bounds: f and x must be aligned and valid for [0, n); result is at least n elements
// launch: grid-stride loop, block size 256

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t* f, float* x, float* result, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float a = x[idx];
    float b = x[idx + 1];
    float h = (b - a) / 2.0f;

    float y1 = f[idx] * h;
    float y2 = f[idx + 1] * h;
    float mid = (a + b) / 2.0f;
    int8_t y_mid = __ldg(&f[(int)(mid - x[0])]);
    float y3 = y_mid * h;

    result[idx] = (y1 + y2 + 4.0f * y3) / 6.0f;
}
