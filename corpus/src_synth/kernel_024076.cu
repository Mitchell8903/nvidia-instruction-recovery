// task: Batched Newton-Raphson for N double functions, with individual iteration limits
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   n - number of functions to process
//         max_iter - maximum number of iterations per function
//         tol - tolerance for convergence
//         x - input/output array of initial guesses and final roots (n doubles)
// bounds: n > 0, max_iter > 0, tol > 0
// launch: grid size = (n + blockDim.x - 1) / blockDim.x, block size = any

__device__ double newton_raphson(double f, double df, double x, double tol, int max_iter) {
    for (int i = 0; i < max_iter; ++i) {
        if (fabs(df) > 1e-15) { // Check to avoid division by zero
            double dx = -f / df;
            if (fabs(dx) <= tol * fabs(x)) return x + dx;
            x += dx;
        } else break;
    }
    return x; // Return the last value if no convergence
}

extern "C" __global__ void kernel_entry(int n, int* max_iter, double* tol, double* x) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        double f = x[idx]; // Function value at x[idx]
        double df = f;     // Derivative approximation (e.g., using finite differences)
        x[idx] = newton_raphson(f, df, x[idx], tol[idx], max_iter[idx]); // Out-of-bounds write
    }
}
