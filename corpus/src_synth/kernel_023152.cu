// task: Batched Trapezoidal Rule for double polynomial (ax^3+bx^2+cx+d) for batched functions, each result stored separately
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x0: start points of intervals, xf: end points of intervals, a, b, c, d: coefficients of polynomials, y: output array for results, n: number of intervals per batch
// bounds: none (all inputs are assumed to be valid)
// launch: grid-stride loop with block size (1, 1, 1) and grid size (n, 1, 1)

__device__ double trapezoidal_rule(double x0, double xf, double a, double b, double c, double d) {
    double h = (xf - x0);
    double y_start = a * x0 * x0 * x0 + b * x0 * x0 + c * x0 + d;
    double y_end = a * xf * xf * xf + b * xf * xf + c * xf + d;
    return h * (y_start + y_end) / 2.0;
}

extern "C" __global__ void kernel_entry(double* x0, double* xf, double* a, double* b, double* c, double* d, double* y, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Modify the bounds check
        y[idx] = trapezoidal_rule(x0[idx], xf[idx], a[idx], b[idx], c[idx], d[idx]);
    }
}
