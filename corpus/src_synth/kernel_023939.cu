// task: Steffensen's method for double, comparing current and previous root estimates
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   f: function to find roots of; x0: initial guess; tol: tolerance; max_iter: maximum number of iterations
// bounds: f is a double-valued function, x0 and tol are doubles, max_iter is an int
// launch: grid-stride loop over the first dimension

__device__ double steffensen(double (*f)(double), double x0, double tol, int max_iter) {
    double x1, x2;
    for (int i = 0; i < max_iter; ++i) {
        x1 = f(x0);
        x2 = f(x1);
        if (x2 - x1 == 0.0 || x1 - x0 == 0.0) break; // Avoid division by zero
        double delta = (x2 - x1) / (f(x2) - f(x1));
        double new_x = x0 - delta * (x2 - x0);
        if (fabs(new_x - x0) < tol) return new_x;
        x0 = new_x; // Removed __syncthreads() here to introduce WAR race
    }
    return x0; // Return last computed value if convergence not reached
}

extern "C" __global__ void kernel_entry(double (*f)(double), double *x0s, double *tolerances, int *max_iters, double *results) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    double x0 = x0s[idx];
    double tol = tolerances[idx];
    int max_iter = max_iters[idx];
    results[idx] = steffensen(f, x0, tol, max_iter);
}
