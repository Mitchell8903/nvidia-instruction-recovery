// task: Halley's method for float, using mixed-precision for derivative calculation
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x0 - initial guess for root (float)
// bounds: 1 << 24 <= blockDim.x * gridDim.x
// launch: min(1 << 24, INT_MAX) / blockDim.x

__device__ float halley_derivative(float x, float fx, float fpx) {
    return fpx / (fx - 0.5f * fpx * x);
}

extern "C" __global__ void kernel_entry(float* x0, int n) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float x = x0[idx];
        for (int i = 0; i < 10; ++i) {
            float fx = x * x - 2.0f; // Example function: f(x) = x^2 - 2
            float fpx = 2.0f * x;
            if (fabs(fx) < 1e-6f) break; // Convergence check
            x -= halley_derivative(x, fx, fpx);
        }
        x0[idx + 1] = x; // Out-of-bounds write here
    }
}
