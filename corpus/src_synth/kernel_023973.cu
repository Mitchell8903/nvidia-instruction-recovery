// task: Warp-level Newton-Raphson for double, using shuffle operations to communicate f(x) and f'(x)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ double newton_raphson(double x0, double tol, int maxiter) {
    double fx, dfx;
    for (int i = 0; i < maxiter; ++i) {
        fx = x0 * x0 - 2.0; // Example function: f(x) = x^2 - 2
        dfx = 2.0 * x0;      // Example derivative: f'(x) = 2x
        double x_new = x0 - fx / dfx;
        if (fabs(x_new - x0) < tol) {
            return x_new;
        }
        x0 = x_new;
    }
    return x0;
}

extern "C" __global__ void kernel_entry(double *x0, double *tol, int *maxiter, double *result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) {
        return;
    }
    if (threadIdx.x < 16) { __syncthreads(); } // Introduce barrier divergence
    result[idx] = newton_raphson(x0[idx], tol[idx], maxiter[idx]);
}
