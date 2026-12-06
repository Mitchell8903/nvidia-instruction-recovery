// task: Batched Secant method for N double equations, storing previous points in global memory
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* f, double* x, double* x_prev, int N, int max_iter, double tol) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    double fx = f[idx];
    double fx_prev = f[idx + N]; // out-of-bounds read
    double x_i = x[idx];
    double x_iprev = x_prev[idx];

    for (int iter = 0; iter < max_iter; ++iter) {
        if (fabs(fx - fx_prev) <= tol * fabs(x_i)) break;
        
        double dx = (fx - fx_prev) / (x_i - x_iprev);
        double x_new = x_i - fx / dx;

        x_iprev = x_i;
        x_i = x_new;
        fx_prev = fx;
        fx = f[idx + N * (iter + 1)];
    }

    x[idx] = x_i; // out-of-bounds write
}
