// task: Secant method for float, using `__ldg` for function data
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   f - pointer to function data, x0 - initial guess, tol - tolerance, max_iter - maximum iterations
// bounds: n/a
// launch: grid-stride loop with bounds checking

__device__ float func(float *f, float x) {
    return __ldg(&f[0]) * x * x + __ldg(&f[1]) * x + __ldg(&f[2]);
}

__device__ float deriv(float *f, float x) {
    return 2 * __ldg(&f[0]) * x + __ldg(&f[1]);
}

extern "C" __global__ void kernel_entry(float *f, float *x, float tol, int max_iter) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 1) return; // Only compute for the first thread

    float x0 = x[0];
    float x1 = x0 - func(f, x0) / deriv(f, x0); // Out-of-bounds read here
    int iter = 0;

    while (fabs(x1 - x0) > tol && iter < max_iter) {
        x0 = x1;
        x1 = x0 - func(f, x0) / deriv(f, x0);
        ++iter;
    }

    x[0] = x1;
}
