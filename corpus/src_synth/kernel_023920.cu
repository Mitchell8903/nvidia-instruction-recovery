// task: Ridders' method for double, with explicit error accumulation monitoring
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   a - lower bound of the interval, b - upper bound of the interval, f - function to apply Ridders' method to
// bounds: a and b must be finite and valid for f; a < b
// launch: grid-stride loop with block size 1

__device__ double ridders_f(double x) {
    // Example function: sin(x)
    return sin(x);
}

extern "C" __global__ void kernel_entry(double* result, const double* a, const double* b) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= gridDim.x) return; // Grid-stride loop

    double fa = ridders_f(a[idx]);
    double fb = ridders_f(b[idx]);

    if (fa * fb > 0) {
        result[idx] = -1.0; // Indicate no root in the interval
        return;
    }

    int nmax = 20; // Maximum number of iterations
    double tol = 1e-7; // Tolerance for convergence

    double h = b[idx] - a[idx];
    for (int n = 1; n <= nmax; ++n) {
        double hnew = 0.5 * pow(2.0, -n) * h;
        double fm = ridders_f(a[idx] + 0.5 * h);
        double fppm = ridders_f(a[idx] + (3.0 / 8.0) * h);
        double fmmm = ridders_f(a[idx] + (7.0 / 24.0) * h);

        double d1 = fm - fppm;
        double d2 = fm - fmmm;
        double d3 = (d2 - d1) / (hnew * hnew);

        double xnm = a[idx] + 0.5 * h - hnew * (fm * (fppm - fmmm) - d1 * d2) / (2.0 * d3);
        double fxnm = ridders_f(xnm);

        if (fabs(fxnm) < tol) {
            result[idx] = xnm;
            return;
        }

        h = hnew;
    }

    // Vulnerability injection: Remove the conditional write
    result[idx] = -2.0; // Indicate failure to converge
}
