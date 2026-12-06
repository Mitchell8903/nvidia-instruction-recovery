// task: Newton-Raphson for double, handling potential division by zero in f'(x)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x0 - initial guess, tolerance - convergence criterion, max_iter - maximum number of iterations
// bounds: None
// launch: Multiple threads per block; each thread computes a single Newton-Raphson iteration for a different initial guess
extern "C" __global__ void kernel_entry(double *x0, double *tolerance, int *max_iter, double *result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    double x = x0[idx];
    double fx, fpx;

    for (int iter = 0; iter < max_iter[0]; ++iter) {
        // Compute f(x)
        fx = x * x - 2.0; // Example function: f(x) = x^2 - 2

        // Compute f'(x)
        if (x == 0.0) {
            fpx = 1e-6; // Avoid division by zero by setting a small non-zero value
        } else {
            fpx = 2.0 * x;
        }

        // Newton-Raphson iteration
        double new_x = x - fx / fpx;

        // Check for convergence
        if (fabs(new_x - x) < tolerance[0]) {
            result[idx + 1] = new_x; // Out-of-bounds write
            break;
        }

        x = new_x;
    }
}
