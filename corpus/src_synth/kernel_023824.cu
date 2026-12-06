// task: Find all float roots of a function within an interval using grid search and Bisection
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   f - function pointer, a - lower bound, b - upper bound, tol - tolerance, max_iter - maximum iterations, num_threads - number of threads per block
// bounds: a < b, tol > 0, max_iter > 0, num_threads > 0
// launch: grid-stride loop with explicit bounds checks

__device__ float f(float x) {
    return x * x - 4.0f; // Example function f(x) = x^2 - 4
}

extern "C" __global__ void kernel_entry(float* roots, float a, float b, float tol, int max_iter, int num_threads) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_threads) {
        int i;
        for (i = 0; i < max_iter && b - a > tol; ++i) {
            float c = (a + b) / 2.0f;
            if (f(c) * f(a) <= 0) {
                b = c;
            } else {
                a = c;
            }
        }
        if (b - a > tol) {
            roots[idx] = (a + b) / 2.0f; // Store root
        } else {
            roots[idx + 1] = -1.0f; // OOB WRITE: idx + 1 instead of idx
        }
    }
}
