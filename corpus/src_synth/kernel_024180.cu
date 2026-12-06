// task: Bisection method for float, outputting a boolean for each root search indicating success
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x0: left endpoint of interval, x1: right endpoint of interval, tol: tolerance for convergence
// bounds: x0 < x1, tol > 0
// launch: grid-stride loop over intervals

__device__ float f(float x) {
    // Example function: f(x) = x^2 - 4
    return x * x - 4;
}

extern "C" __global__ void kernel_entry(float* x0, float* x1, float* tol, bool* results, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float a = x0[idx];
    float b = x1[idx];  // Out-of-bounds read here
    float t = tol[idx];

    while (b - a > 2.0f * t) {
        float m = (a + b) / 2.0f;
        if (f(m) * f(a) < 0) {
            b = m;
        } else {
            a = m;
        }
    }

    results[idx] = f((a + b) / 2.0f) * f(a) <= 0.0f;
}
