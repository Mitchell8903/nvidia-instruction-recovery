// task: Inverse Quadratic Interpolation for float, with an early exit if root found quickly
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   f0, f1, f2: function values at points x0, x1, x2 respectively
// bounds: x0 < x1 < x2
// launch: grid-stride loop with stride 3
extern "C" __global__ void kernel_entry(float* result, float f0, float f1, float f2) {
    long long idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx % 3 != 0) return;

    float x0 = idx;
    float x1 = idx + 1;
    float x2 = idx + 2;

    // Inverse Quadratic Interpolation
    float a = f0 * f1 / (f0 - f2);
    float b = f1 * f2 / (f1 - f0);
    float c = f2 * f0 / (f2 - f1);

    float x_new = (a + b + c) / 3.0f;

    // Early exit if root found quickly
    if (fabs(x_new - x1) < 1e-5) {
        result[idx] = x_new;
        return;
    }

    // Bounds check and assignment
    if (x_new > x0 && x_new < x2) {
        result[idx] = x_new;
    } else {
        result[idx] = x1; // Fallback to midpoint
    }

    __syncthreads();  // Divergent barrier, will cause synccheck error
}
