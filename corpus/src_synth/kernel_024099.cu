// task: Muller's method for double, searching for roots with negative real part
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x0, x1, x2, f0, f1, f2: initial points and function values
// bounds: none (x0, x1, x2 should not be collinear)
// launch: 3 grid threads, 1 block thread
extern "C" __global__ void kernel_entry(double* x0, double* x1, double* x2, double* f0, double* f1, double* f2) {
    const int idx = threadIdx.x;

    if (idx == 0) {
        double h0 = *x1 - *x0;
        double h1 = *x2 - *x1;
        double a = (*f0 - *f1) / h0 - (*f1 - *f2) / h1;
        double b = (*f2 - 2 * *f1 + *f0) / (h1 * h0);
        double c = *f1;

        double D = sqrt(b * b - 4 * a * c);
        double x3;

        if (b > 0) {
            x3 = *x2 - (2 * c) / (b + D);
        } else {
            x3 = *x2 - (2 * c) / (b - D);
        }

        __syncthreads(); // Introduce barrier divergence here

        *x0 = *x1;
        *x1 = *x2;
        *x2 = x3;

        double f3 = (*f1 - (*f2 - 2 * *f1 + *f0)) / h1 * h1;

        *f0 = *f1;
        *f1 = *f2;
        *f2 = f3;
    }
}
