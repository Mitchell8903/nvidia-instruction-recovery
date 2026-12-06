// task: Newton-Raphson for double, using `__shfl_sync` to average derivative among warps
// injection_type: safe

#include <cuda_runtime.h>

// args:   x0: initial guess, tol: tolerance, max_iter: maximum iterations
// bounds: x0 is within double range, tol > 0, max_iter > 0
// launch: grid-stride loop, block size should be a multiple of warp size

__device__ double f(double x) {
    return x * x - 2.0; // Example function: x^2 - 2 = 0
}

__device__ double df(double x) {
    return 2.0 * x; // Derivative of the function
}

extern "C" __global__ void kernel_entry(double* x, double tol, int max_iter) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    double xi = x[idx];

    for (int iter = 0; iter < max_iter; ++iter) {
        double fi = f(xi);
        double dfi = df(xi);

        if (fabs(dfi) < tol) break;

        double xi_new = xi - fi / dfi;
        xi = __shfl_sync(0xFFFFFFFF, xi_new, 0); // Average among warps

        if (fabs(xi - xi_new) < tol) break;
    }

    x[idx] = xi;
}
