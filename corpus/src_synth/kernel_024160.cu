// task: Inverse Quadratic Interpolation for double, with a check for the derivative value
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x0, x1, x2 - input points, f0, f1, f2 - function values at the points, dfx - derivative value at x1
// bounds: x0 <= x1 <= x2, f0 * f2 < 0 (different signs), |dfx| > 0
// launch: grid-stride loop with x0, x1, x2 and f0, f1, f2 as global memory inputs, dfx as shared memory input

extern "C" __global__ void kernel_entry(double *x0, double *x1, double *x2, double *f0, double *f1, double *f2, double *dfx) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    double x = x1[idx];
    double f = f1[idx];
    double df = dfx[idx];

    double a, b, c;
    if (df != 0.0) {
        a = (f2[idx] - f0[idx]) / (x2[idx] - x0[idx]);
        b = (f0[idx] * (x1[idx] - x2[idx]) + f2[idx] * (x2[idx] - x0[idx])) / (x0[idx] - x2[idx]);
        c = 0.0; // quadratic term is not needed for inverse interpolation
    } else {
        a = (f2[idx] - f0[idx]) / (x2[idx] - x0[idx]);
        b = (f0[idx] * (x1[idx] - x2[idx]) + f2[idx] * (x2[idx] - x0[idx])) / (x0[idx] - x2[idx]);
    }

    double xi = x - a / (2.0 * df);
    xi = max(xi, min(x0[idx], x2[idx]));
    xi = min(xi, max(x0[idx], x2[idx]));

    // Injected WAW data race vulnerability
    x1[idx] = xi; // Removed if (threadIdx.x == 0) guard
}
