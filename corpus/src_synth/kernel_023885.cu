// task: Halley's method for double polynomial, coefficients in constant memory
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   p: pointer to polynomial coefficients, x0: initial guess, max_iter: maximum iterations, tol: tolerance
// bounds: p is a valid pointer to an array of 3 doubles, x0 is a double, max_iter is an int, tol is a double
// launch: grid-stride loop over one element per thread

__device__ double halley_next(double p0, double p1, double p2) {
    return (p0 * p0 - 3.0 * p0 * p1 + 2.0 * p2) / (2.0 * (p0 - p1));
}

extern "C" __global__ void kernel_entry(const double* __restrict__ p, double* __restrict__ x, int max_iter, double tol) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    double x0 = x[idx];
    double x1;

    for (int iter = 0; iter < max_iter; ++iter) {
        double p0 = p[0];
        double p1 = p[1];
        double p2 = p[2];

        x1 = halley_next(p0, p1, p2);
        if (fabs(x1 - x0) < tol) {
            break;
        }
        x0 = x1;
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); }  // Introduce barrier divergence
    x[idx] = x1;
}
