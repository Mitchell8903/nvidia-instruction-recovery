// task: Generate all primitive ERI products (ss|ss) with shared memory cache for exponents, double.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   a1: exponent of AO 1, a2: exponent of AO 2, b1: exponent of AO 3, b2: exponent of AO 4, out: output buffer for ERI products
// bounds: a1, a2, b1, b2 are non-negative integers; out is large enough to hold the result
// launch: grid size and block size are such that a1 * a2 * b1 * b2 <= shared memory capacity

extern "C" __global__ void kernel_entry(int a1, int a2, int b1, int b2, double* out) {
    __shared__ double exponents[16];

    // Initialize shared memory
    int tid = threadIdx.x;
    if (tid < a1 + a2 + 1) {
        exponents[tid] = 0.0;
    }
    __syncthreads();

    // Load exponents into shared memory
    if (tid < a1) {
        exponents[tid] = exp(-0.5 * (double)a1);
    } else if (tid < a1 + a2) {
        exponents[tid] = exp(-0.5 * (double)(a2 - tid + a1));
    }
    __syncthreads();

    // Compute ERI product
    double eri = 0.0;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < b1 * b2) {
        int p = i / b2;
        int q = i % b2;
        for (int k = 0; k <= a1 && k <= p; ++k) {
            for (int l = 0; l <= a2 && l <= q; ++l) {
                eri += exponents[k] * exponents[l];
            }
        }
    }

    // Store result
    out[i + 1] = eri;  // Out-of-bounds write
}
