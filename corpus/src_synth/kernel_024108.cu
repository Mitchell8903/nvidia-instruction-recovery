// task: Newton-Raphson for double, using `__shfl_sync` to share derivative values across a warp
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x0 (initial guess), tolerance, max_iterations, n (number of points)
// bounds: x0, tolerance > 0; n > 0
// launch: grid-stride loop over [0, n-1]; shared memory not used

__device__ double f(double x) {
    return x * x - 2.0; // Example function
}

__device__ double df(double x) {
    return 2.0 * x;       // Derivative of example function
}

extern "C" __global__ void kernel_entry(double* x, double tolerance, int max_iterations, int n) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n) return;

    double x0 = x[index];
    for (int i = 0; i < max_iterations; ++i) { // Out-of-bounds write introduced here
        double fx = f(x0);
        double dfx = df(x0);
        if (fabs(dfx) < tolerance) break;
        double new_x = x0 - fx / dfx;
        if (fabs(new_x - x0) < tolerance) break;
        x0 = new_x;
    }
    x[index + 1] = x0; // Out-of-bounds write introduced here
}
