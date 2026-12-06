// task: Perform a geometry optimization step using BFGS update (double, vector updates).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x_in - input position vector
//         g_in - input gradient vector
//         s_in - search direction vector
//         y_in - change in gradient vector
//         hess_in - inverse Hessian approximation (shared memory)
//         step_size - step size for the update
// bounds: None
// launch: Kernel should be launched with enough threads per block to fit the entire vector into shared memory.

extern "C" __global__ void kernel_entry(double* x_in, double* g_in, double* s_in, double* y_in, double* hess_in, double step_size) {
    const int idx = threadIdx.x;

    // Shared memory for vectors
    __shared__ double x[256];
    __shared__ double g[256];
    __shared__ double s[256];
    __shared__ double y[256];

    // Load data into shared memory
    if (idx < 256) {
        x[idx] = x_in[idx];
        g[idx] = g_in[idx];
        s[idx] = s_in[idx];
        y[idx] = y_in[idx];
    }

    __syncthreads();

    // Compute BFGS update for the inverse Hessian
    double rho = 1.0 / (y[idx] * s[idx]);
    double alpha = rho * g[idx] * s[idx];
    if (idx % 2 == 0) {
        hess_in[idx] += y[idx] * y[idx] * rho - alpha * (hess_in[idx] * s[idx]) * (hess_in[idx] * s[idx]);
    }
    __syncthreads();

    // Update position and gradient
    x_in[idx] = x[idx] + step_size * hess_in[idx];
    g_in[idx] = g[idx] + step_size * hess_in[idx];

    __syncthreads();
}
