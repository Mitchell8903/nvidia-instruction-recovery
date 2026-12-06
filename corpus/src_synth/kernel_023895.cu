// task: False Position for double, with relaxed convergence criteria
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   a: function pointer to evaluate f(x), x0: initial guess 1, x1: initial guess 2, tol: tolerance, max_iter: maximum iterations
// bounds: x0 and x1 must have opposite signs; tol > 0, max_iter > 0
// launch: grid-stride loop with varying block sizes

extern "C" __global__ void kernel_entry(double (*f)(double), double *x0, double *x1, double *tol, int *max_iter, double *result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    double x_prev = x0[idx];
    double x_next = x1[idx]; // Out-of-bounds read here
    while (*max_iter > 0) {
        if ((x_next - x_prev) < *tol) break;
        double fx_prev = f(x_prev);
        double fx_next = f(x_next);
        if (fx_prev * fx_next >= 0) { // Sign change check
            x_prev = x_next;
            fx_prev = fx_next;
        }
        double new_x = x_next - fx_next * (x_next - x_prev) / (fx_next - fx_prev);
        if (isnan(new_x) || isinf(new_x)) break;
        x_prev = x_next;
        x_next = new_x;
        (*max_iter)--;
    }

    result[idx] = x_next;
}
