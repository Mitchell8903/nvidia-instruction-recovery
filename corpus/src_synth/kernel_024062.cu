// task: Warp-level Secant method for half-precision, sharing function values within warp
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x0: initial guess, x1: next guess, f0: function value at x0, f1: function value at x1
// bounds: None
// launch: Grid-stride loop with no bounds checks

__device__ float half_secant(float x0, float x1, float f0, float f1) {
    return x1 - (x1 - x0) * f1 / (f1 - f0);
}

extern "C" __global__ void kernel_entry(float* x, const float* fx, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= n) {  // Injection point: change '<' to '<='
        float x0 = x[i];
        float x1 = x[i + 1];  // Injection point: change 'i' to 'i + 1'
        float f0 = fx[i];
        float f1 = fx[i + 1];
        float x2 = half_secant(x0, x1, f0, f1);
        x[i] = x2;
    }
}
