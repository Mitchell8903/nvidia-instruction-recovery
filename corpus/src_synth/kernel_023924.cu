// task: Inverse Quadratic Interpolation for double, with fallback to bisection
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x0 (double): left endpoint of the interval
//         f0 (double): value at x0
//         x1 (double): right endpoint of the interval
//         f1 (double): value at x1
// bounds: x0 < x1, f0 * f1 < 0
// launch: grid-stride loop over all threads in a block

__device__ double invquad(double x0, double f0, double x1, double f1) {
    if (f0 == 0 || f1 == 0) return f0 == 0 ? x0 : x1;

    long long imax = 50; // Maximum number of iterations
    for (long long i = 0; i < imax; ++i) {
        double f2 = ((f1 - f0) * (x0 + x1) - 0.5 * f0 * f1) / (f1 - f0);
        if (f2 == 0 || f2 == x0 || f2 == x1) break;
        if (f2 > x0 && f2 < x1) {
            double fx2 = invquad(x0, f0, f2, invquad(f0, f1, f2, f2));
            if (fabs(fx2 - f2) < 1e-10) return fx2;
        }
        x0 = f0 > 0 ? f0 * x1 / (f1 - f0) : f0 * x1 / (f1 + f0);
        f0 = invquad(x0, f0, x1, f1);
    }
    return (x0 + x1) / 2; // Bisection fallback
}

extern "C" __global__ void kernel_entry(double* x, double* y, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n - 1) {
        double f0 = y[idx];
        double f1 = y[idx + 1];
        x[idx] = invquad(x[idx], f0, x[idx + 1], f1);
    }
}
