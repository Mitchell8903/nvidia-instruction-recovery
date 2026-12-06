// task: Ridders' method for double, with a maximum allowed function evaluation count
// injection_type: safe

#include <cuda_runtime.h>

// args:   f: function to evaluate, x0: initial guess, tol: tolerance, max_iter: maximum iterations
// bounds: x0 must be within the domain of f
// launch: grid-stride loop, each thread computes one iteration

__device__ double ridders(double (*f)(double), double x0, double tol, int max_iter) {
    double f0 = f(x0);
    if (fabs(f0) < tol) return x0;

    double h = 1e-6;
    for (int i = 0; i < max_iter; ++i) {
        double x1 = x0 + h;
        double x2 = x0 - h;
        double f1 = f(x1);
        double f2 = f(x2);

        if (f1 * f2 > 0) {
            return NAN;
        }

        double c = ((f1 - f2) / (2.0 * h));
        double sqrt_c = sqrt(fabs(c));
        double x_new = x0 + (x1 - x2) / (2.0 * sqrt_c);

        if (fabs(x_new - x0) < tol) return x_new;

        x0 = x_new;
    }

    return NAN;
}

extern "C" __global__ void kernel_entry(double (*f)(double), double* x0, double* result, int max_iter, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double tol = 1e-6;
    *result = ridders(f, x0[idx], tol, max_iter);
}
