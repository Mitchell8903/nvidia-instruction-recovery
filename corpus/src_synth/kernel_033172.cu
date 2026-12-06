// task: Compute 384-bit Montgomery reduction `(T*R^-1)%m` (shared memory for `m` and `R_inv`)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   T - input data, m - modulus, R_inv - inverse of R modulo m
// bounds: T and m must be properly aligned in shared memory; R_inv is precomputed
// launch: One block with threads equal to the number of bits in T

extern "C" __global__ void kernel_entry(unsigned long long *T, unsigned long long *m, unsigned long long *R_inv) {
    const int tid = threadIdx.x;
    const int num_bits = 384;

    // Load shared memory
    __shared__ unsigned long long shared_m[6];
    __shared__ unsigned long long shared_R_inv[2];

    if (tid < 512) {
        shared_m[tid >> 6] = m[tid >> 6];
        shared_R_inv[tid >> 6] = R_inv[tid >> 6];
    }
    __syncthreads();

    // Compute the Montgomery reduction
    unsigned long long a = T[tid];
    for (int i = num_bits - 1; i >= 0; --i) {
        unsigned long long u = ((a & 0x3FFFFFFF) * shared_R_inv[0]) >> 62;
        unsigned long long v = u * shared_m[0];
        a += v << 2;
        a >>= (tid < 512 && i == 0 ? 0 : 64);
    }

    // Store the result
    T[tid + 1] = a & 0xFFFFFFFFFFFFFFFF;  // Shifted write index by +1
}
