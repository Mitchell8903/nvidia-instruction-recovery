// task: Inverse Quadratic Interpolation for double, with early exit if bracket found
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x0: left bound of the interval, x1: right bound of the interval, f0: function value at x0, f1: function value at x1, max_iter: maximum number of iterations
// bounds: x0 < x1 and f0 * f1 <= 0.0
// launch: grid stride loop with dynamic shared memory

__device__ double invquad(double x0, double x1, double f0, double f1, int max_iter) {
    double x2 = (x0 + x1) / 2.0;
    double f2 = 0.0;
    for (int iter = 0; iter < max_iter; ++iter) {
        if (f2 * f2 > 0.0) {
            break;
        }
        double a = (x2 - x1) / (x0 - x2);
        double b = (x2 - x0) / (x1 - x2);
        double c = (x0 - x1) / (x2 - x1);
        f2 = a * f0 + b * f1 + c * (f0 - f1);
        if (fabs(f2) < fabs(f0)) {
            x0 = x1;
            f0 = f1;
        }
        x1 = x2;
        f1 = f2;
        x2 = (x0 + x1) / 2.0;
    }
    return x2;
}

extern "C" __global__ void kernel_entry(double *result, double *x0, double *x1, double *f0, double *f1, int *max_iter, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        result[idx] = invquad(x0[idx], x1[idx], f0[idx], f1[idx], max_iter[idx]);
    }
}
