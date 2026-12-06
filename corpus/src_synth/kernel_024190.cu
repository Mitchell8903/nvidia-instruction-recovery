// task: Laguerre's method for float polynomial, processing coefficients in parallel within a warp
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* coefficients, float* roots, int degree) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= degree) return;

    float p = 0.0f;
    for (int i = 0; i <= degree; ++i) {
        p += coefficients[i] * pow(idx, i);
    }

    roots[idx + 1] = idx - p / coefficients[degree]; // OOB WRITE
}
