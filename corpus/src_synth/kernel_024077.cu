// task: Batched Secant method for N float functions, each thread using its own history array
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* f: function values at points x0 and x1; float* df: derivative values at points x0 and x1; float* x0: initial guesses for roots; float* x1: history array to store previous estimates; int* iters: number of iterations; float tol: tolerance for convergence
// bounds: 0 <= n < blockDim.x; f, df, x0, x1 are valid pointers; x0 and x1 must be initialized with valid values
// launch: gridDim.x = ceil(n / blockDim.x); blockDim.x >= 2

__device__ float secant_method(float f0, float f1, float x0, float x1) {
    if (f0 == f1) return -1.0f; // Avoid division by zero
    return x1 - f1 * (x1 - x0) / (f1 - f0);
}

extern "C" __global__ void kernel_entry(float* f, float* df, float* x0, float* x1, int* iters, float tol) {
    const int n = blockDim.x;
    const int idx = threadIdx.x;

    if (idx >= n) return;

    float x_new, x_old = x0[idx];
    for (int i = 0; i < *iters; ++i) {
        x_new = secant_method(f[idx], f[idx + n], x_old, x1[idx]);
        if (fabsf(x_new - x_old) <= tol * fabsf(x_new)) break;
        // Race condition introduced here
        x0[idx] = x_new;  // Replace atomicAdd with plain write
    }
}
