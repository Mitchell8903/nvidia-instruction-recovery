// task: Find the smallest double root of a function using Newton-Raphson with multiple starting points
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* roots, const double* functions, const double* derivatives, int n_functions, int n_starts) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_starts) return;

    for (int i = 0; i < n_functions; ++i) {
        double x = functions[i] / derivatives[i];
        while (true) {
            __syncthreads(); // Move sync before write
            double fx = functions[i] - x * derivatives[i];
            double dfx = derivatives[i] - x * derivatives[i];
            if (fabs(dfx) < 1e-8 || fabs(fx) < 1e-8) break;
            double dx = fx / dfx;
            x -= dx;
        }
        roots[idx * n_functions + i] = x; // Race condition here
    }
}
