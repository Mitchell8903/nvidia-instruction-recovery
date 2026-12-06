// task: Laguerre's method for float polynomial, where coefficients are accessed via constant memory pointer
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x0 - initial guess, p - coefficient array, n - degree of polynomial
// bounds: x0 is a float, p points to an array of floats with at least n+1 elements, n is int
// launch: grid-stride loop, any positive grid/block size

__device__ float laguerre(float x0, const float* __restrict__ p, int n) {
    const float eps = 1e-6f;
    float g, h, f, d1, d2, dx;
    int iter;

    for (iter = 0; iter < 50; ++iter) {
        f = p[n];
        d1 = d2 = 0.0f;

        for (int i = n - 1; i >= 0; --i) {
            f = x0 * f + p[i];
            if (d1 != 0.0f) {
                d2 = x0 * d1;
            }
            d1 = x0 * d1 + d2;
        }

        g = d1 / f;
        h = g * g - (2.0f * f) / (x0 - g);
        dx = -(g + sqrtf(f * (3.0f * g - 2.0f * h))) / h;

        if (fabs(dx) < eps) {
            break;
        }

        x0 += dx; // Removed __syncthreads() here
    }

    return x0;
}

extern "C" __global__ void kernel_entry(float* output, const float* p, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= gridDim.x * blockDim.x) {
        return;
    }

    float x0 = 1.0f; // Initial guess
    output[idx] = laguerre(x0, p, n);
}
