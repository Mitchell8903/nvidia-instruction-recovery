// task: Inverse Quadratic Interpolation for double, providing custom convergence epsilon
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x0: first point, x1: second point, x2: third point, y0: function value at x0, y1: function value at x1, y2: function value at x2, eps: convergence epsilon, result: output interpolation result
// bounds: none
// launch: grid-stride loop over all threads; each thread processes a unique set of points

__device__ double inverse_quadratic_interpolation(double x0, double x1, double x2, double y0, double y1, double y2, double eps) {
    double a = (x0 * y1 - x1 * y0) / ((x0 - x1) * (x0 - x2));
    double b = (x1 * y0 - x0 * y1) / ((x1 - x0) * (x1 - x2));
    double c = (x0 * x1 * y2 - x0 * x2 * y1 - x1 * x2 * y0) / ((x0 - x1) * (x1 - x2) * (x0 - x2));
    double x_new = x0 - a / (2.0 * c);
    return x_new;
}

extern "C" __global__ void kernel_entry(double* x0, double* x1, double* x2, double* y0, double* y1, double* y2, double* eps, double* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        double x_new = inverse_quadratic_interpolation(x0[idx], x1[idx], x2[idx + 1], y0[idx], y1[idx], y2[idx], eps[idx]);
        result[idx] = x_new;
    }
}
