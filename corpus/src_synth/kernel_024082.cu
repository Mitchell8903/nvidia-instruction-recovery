// task: Brent's method for double, where the function is defined by a lambda expression
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   f: The function to find the root of; x0: Initial guess; tol: Tolerance; max_iter: Maximum number of iterations
// bounds: f must be continuous and have a unique root in the interval [x0 - 1, x0 + 1]
// launch: Any positive grid/block size
extern "C" __global__ void kernel_entry(double (*f)(double), double* x0, double* tol, int* max_iter) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1) return;

    double x_prev = *x0;
    double x_curr = *x0 - 1.0; // Out-of-bounds read here
    int iter = 0;

    while (iter < *max_iter && fabs(x_curr - x_prev) > *tol) {
        double f_x_prev = f(x_prev);
        double f_x_curr = f(x_curr);

        if (f_x_prev == f_x_curr) break; // Avoid division by zero

        double x_next = x_curr - f_x_curr * (x_curr - x_prev) / (f_x_curr - f_x_prev);
        if (fabs(x_next - x_curr) < *tol) {
            *x0 = x_next;
            return;
        }

        x_prev = x_curr;
        x_curr = x_next;
        ++iter;
    }
}
