// task: Newton-Raphson for double function with finite difference derivative
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x0: initial guess, tol: tolerance, max_iter: maximum iterations
// bounds: x0 should be within valid range for f and f_prime
// launch: grid-stride loop with single block; linear index i represents the function input

__device__ double f(double x) {
    return x * x - 2.0; // Example function: square root
}

__device__ double f_prime(double x) {
    return 2.0 * x; // Derivative of f(x)
}

extern "C" __global__ void kernel_entry(const double *x0, const double tol, const int max_iter, double *results) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= gridDim.x * blockDim.x) return; // Bounds check

    double x = x0[i];
    for (int iter = 0; iter < max_iter; ++iter) {
        double fx = f(x);
        __syncthreads(); // Added synchronization barrier
        if (fabs(fx) < tol) break;
        double dfx = f_prime(x);
        if (fabs(dfx) < tol) break;
        x -= fx / dfx;
    }
    results[i] = x;
}
