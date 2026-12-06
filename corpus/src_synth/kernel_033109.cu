// task: Compute 1024-bit modular multiplication `(a*b)%m` with Montgomery multiplication (arbitrary precision)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   a - input operand, b - input operand, m - modulus, r - Montgomery constant, t - temporary array for modular reduction
// bounds: a, b, and m must be 1024-bit positive integers. r is the Montgomery constant corresponding to m. t has at least 2048 bits of space.
// launch: grid stride loop over 32 threads per block
extern "C" __global__ void kernel_entry(const unsigned char *a, const unsigned char *b, const unsigned char *m, const unsigned char *r, unsigned char *t) {
    extern __shared__ unsigned int smem[];

    // Initialize shared memory to zero
    for (int i = threadIdx.x; i < 1024; ++i) {
        smem[i] = 0;
    }
    __syncthreads();

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int carry = 0;

    // Load a and b into shared memory
    if (idx < 512) {
        smem[idx] = a[idx];
        smem[512 + idx] = b[idx];
    }
    __syncthreads();

    // Montgomery multiplication loop
    for (int j = 0; j < 1024; ++j) {
        unsigned int product = smem[j] * smem[1024 + j];
        carry += product;
        if (carry < product) {
            carry++;
        }
        // Inject WAW data race by removing the conditional write
        smem[idx + j] += carry >> 32;  // WAW race here
        carry &= 0xFFFFFFFF;
    }

    // Reduction using Montgomery constant
    for (int s = 512; s > 0; s >>= 1) {
        __syncthreads();
        if (idx < s) {
            unsigned int addend = (unsigned long long)smem[idx + s] * r[1024];
            smem[idx] += addend;
            carry += smem[idx] >> 32;
            smem[idx] &= 0xFFFFFFFF;
        }
    }

    // Apply modulus
    __syncthreads();
    if (idx < 512) {
        unsigned int result = smem[idx];
        if (result >= m[1024]) {
            smem[idx] -= m[1024];
        }
    }

    // Store the result in t
    if (idx < 512) {
        t[idx] = smem[idx];
    }
}
