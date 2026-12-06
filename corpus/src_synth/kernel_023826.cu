// task: Root finding for N-dimensional float system using Newton's method with finite difference Jacobian
// injection_type: safe

#include <cuda_runtime.h>

// args:   x (input/output), f (function values), J (Jacobian matrix), n (dimension)
// bounds: N > 0, gridDim.x * blockDim.x >= n
// launch: 1 block per thread, with at least one thread per dimension

__device__ float finite_difference_jacobian(float* __restrict__ x, float* __restrict__ f, int n, float h) {
    float j = 0.0f;
    for (int i = 0; i < n; ++i) {
        float orig_x = x[i];
        x[i] += h;
        float fx_plus_h = f[i];
        x[i] -= 2 * h;
        float fx_minus_h = f[i];
        x[i] = orig_x;
        j += (fx_plus_h - fx_minus_h) / (2 * h);
    }
    return j;
}

extern "C" __global__ void kernel_entry(float* x, float* f, float* J, int n, float h) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < n) {
        float x_val = x[idx];
        float fx = f[idx];
        float jacobian = finite_difference_jacobian(x, f, n, h);
        x[idx] -= fx / jacobian;
    }
}
