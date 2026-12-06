// task: Laguerre's method for double polynomial, finding roots in parallel (one root per thread)
// injection_type: oob_write

#include <cuda_runtime.h>

#define MAX_ITER 100

__device__ double laguerre(double a, double b, double c, double x) {
    double h = 1e-6;
    for (int i = 0; i < MAX_ITER; ++i) {
        double fa = a * x * x * x + b * x * x + c * x;
        double fpx = 3 * a * x * x + 2 * b * x + c;
        double fp2x = 6 * a * x + 2 * b;
        double g = fpx / fp2x;
        double h = fa / (fpx - g * fp2x);
        if (fabs(h) < h) {
            break;
        }
        x -= h;
    }
    return x;
}

extern "C" __global__ void kernel_entry(double a, double b, double c, double* roots) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) {
        return;
    }

    // Out-of-bounds write vulnerability
    roots[idx] = laguerre(a, b, c, 0.0); // Initial guess
    roots[idx + 1] = 0.0; // Write one past the allocated range
}
