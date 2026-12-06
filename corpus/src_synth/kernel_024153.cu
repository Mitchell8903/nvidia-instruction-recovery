// task: Secant method for double, for functions that are monotonic
// injection_type: safe

// args:   f: function pointer to evaluate, a: initial guess 1, b: initial guess 2, tolerance: stopping criterion, maxIter: maximum number of iterations
// bounds: a < b, tolerance > 0, maxIter > 0
// launch: grid stride loop, each thread computes one iteration

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double (*f)(double), double* a, double* b, double* tolerance, int* maxIter, double* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1) return; // Only one thread runs

    double x0 = a[0];
    double x1 = b[0];
    double f_x0 = (*f)(x0);
    double f_x1 = (*f)(x1);

    for (int i = 0; i < maxIter[0]; ++i) {
        if (fabs(f_x1 - f_x0) <= tolerance[0]) break;
        
        double x2 = x1 - f_x1 * (x1 - x0) / (f_x1 - f_x0);
        double f_x2 = (*f)(x2);

        if (fabs(f_x2) < fabs(f_x1)) {
            x0 = x1;
            f_x0 = f_x1;
            x1 = x2;
            f_x1 = f_x2;
        } else {
            x0 = x2;
            f_x0 = f_x2;
        }
    }

    result[0] = x1;
}
