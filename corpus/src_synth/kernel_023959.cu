// task: Bisection method for float, returning the midpoint if convergence isn't met in max iterations
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   a - lower bound of the interval, b - upper bound of the interval,
//         f - function to evaluate, tol - tolerance for convergence, max_iter - maximum number of iterations
// bounds: a < b, tol > 0, max_iter > 0
// launch: 1 block with at least one thread

__device__ float f(float x) {
    return x * x - 2.0f; // Example function: find root of x^2 - 2 = 0
}

extern "C" __global__ void kernel_entry(float* result, float a, float b, float tol, int max_iter) {
    if (a >= b || tol <= 0 || max_iter <= 0) {
        *result = -1.0f; // Invalid input case
        return;
    }

    for (int i = 0; i < max_iter; ++i) {
        float c = (a + b) / 2.0f;
        if (abs(f(c)) <= tol) {
            *result = c;
            return;
        }
        if (threadIdx.x % 2 == 0 && f(a) * f(c) < 0) { // Injected barrier divergence
            b = c;
        } else if (threadIdx.x % 2 != 0 && f(a) * f(c) >= 0) {
            a = c;
        }
    }

    *result = (a + b) / 2.0f; // Return midpoint if no convergence
}
