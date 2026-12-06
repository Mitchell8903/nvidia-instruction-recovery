// task: Newton-Raphson for double function with guarded steps (safeguarded Newton)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x0: initial guess, f: function value, df: derivative value
// bounds: none
// launch: grid-stride loop, no bounds checking needed on input

__device__ double safeguarded_newton(double x0, double f, double df) {
    if (df == 0.0) return x0; // Avoid division by zero
    double x1 = x0 - f / df;
    if (x1 == x0) return x1; // Convergence check
    return x1;
}

extern "C" __global__ void kernel_entry(double* results, const double* x0s, const double* fs, const double* dfs, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= n) { // Change from < to <=
        results[i] = safeguarded_newton(x0s[i], fs[i], dfs[i]);
    }
}
