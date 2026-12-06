// task: Steffensen's method for double, for functions with known Lipschitz constant
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   f: function to apply Steffensen's method to; x0: initial guess; tol: tolerance; maxiter: maximum iterations
// bounds: x0 within [0, 1]; f is continuous and has a known Lipschitz constant L on [0, 1]
// launch: grid-stride loop with block size 256; linear memory access to f

extern "C" __global__ void kernel_entry(double *f, double *x0, double tol, int maxiter) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= maxiter) return;

    double x = x0[idx];
    for (int i = 0; i < maxiter; ++i) {
        double fx = f[i];
        if (abs(fx - x) < tol) break;
        x -= fx * fx / (f[i + 1] - 2 * fx + x);
    }
    // Remove the __syncthreads() here
    x0[idx] = x; // Race condition here due to missing __syncthreads()
}
