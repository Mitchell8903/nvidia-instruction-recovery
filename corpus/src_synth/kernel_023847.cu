// task: Steffensen's method for double, outputting error bounds for the root
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *x, double *fx, double *dx, int *max_iter, double *error_bounds) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    double xi = x[idx];
    double fxi = fx[idx];
    double dxi = dx[idx];
    int maxIter = max_iter[idx];
    double epsilon = 1e-10;

    for (int i = 0; i < maxIter; ++i) {
        double f2xi = fx[i + idx * maxIter];
        if (fabs(f2xi - fxi) > epsilon) {
            xi -= fxi * dxi / (f2xi - fxi);
            fxi = fx[i + idx * maxIter];
            error_bounds[idx] = fabs(xi - x[idx]);
        }
    }

    x[idx] = xi;
}
