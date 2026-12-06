// task: Batched field multiplication (a*b) in GF(2^m) using irreducible polynomial for m=256.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ unsigned int field_multiply(unsigned int a, unsigned int b) {
    unsigned int result = 0;
    for (int i = 0; i < 32; ++i) {
        if ((a & 1) == 1) {
            result ^= b;
        }
        if (b & 0x80000000) {
            b <<= 1;
            b ^= 0xF4C13B71; // Irreducible polynomial x^256 + x^8 + x^5 + x^4 + 1
        } else {
            b <<= 1;
        }
        a >>= 1;
    }
    return result;
}

extern "C" __global__ void kernel_entry(unsigned int *a, unsigned int *b, unsigned int *c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = field_multiply(a[idx], b[idx]);
    }
    __syncthreads(); // Moved inside the if block
}
