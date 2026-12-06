// task: Compute 512-bit Montgomery modular exponentiation `(base^exp)%mod` (optimized for specific modulus)
// injection_type: safe

#include <cuda_runtime.h>

// args:   base - input base value, exp - input exponent value, mod - input modulus value
// bounds: base, exp, and mod must be within 512-bit range
// launch: grid size should be a power of two, block size should be 32

__device__ __forceinline__ unsigned int montgomery_mul(unsigned int a, unsigned int b, unsigned int m) {
    return (unsigned long long)a * b >> 32;
}

__device__ __forceinline__ unsigned int montgomery_add(unsigned int a, unsigned int b, unsigned int m) {
    unsigned int sum = a + b;
    return (sum >= m) ? sum - m : sum;
}

extern "C" __global__ void kernel_entry(const unsigned int *base, const unsigned int *exp, const unsigned int *mod, unsigned int *result) {
    __shared__ unsigned int sh_mem[32];

    // Initialize shared memory
    for (int i = threadIdx.x; i < 16; ++i) {
        sh_mem[i] = base[threadIdx.x];
        sh_mem[i + 16] = mod[threadIdx.x];
    }
    __syncthreads();

    unsigned int x[2] = {0, 1};
    for (int i = 31; i >= 0; --i) {
        unsigned int bit = (exp[0] >> i) & 1;
        if (bit) {
            x[0] = montgomery_add(montgomery_mul(x[0], sh_mem[0], sh_mem[8]), sh_mem[2], sh_mem[8]);
            x[1] = montgomery_add(montgomery_mul(x[1], sh_mem[1], sh_mem[9]), sh_mem[3], sh_mem[9]);
        }
        if (x[1] != 0) {
            x[0] = montgomery_add(montgomery_mul(x[0], sh_mem[4], sh_mem[8]), sh_mem[6], sh_mem[8]);
            x[1] = montgomery_add(montgomery_mul(x[1], sh_mem[5], sh_mem[9]), sh_mem[7], sh_mem[9]);
        }
        __syncthreads();
    }

    // Store result
    if (threadIdx.x == 0) {
        result[blockIdx.x] = x[0];
    }
}
