// task: Batched field exponentiation (a^e mod p) for 256-bit primes.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   a - base, e - exponent, p - prime
// bounds: none
// launch: grid stride loop with shared memory

__device__ unsigned long long mod_exp(unsigned long long base, unsigned long long exp, unsigned long long mod) {
    unsigned long long result = 1;
    while (exp > 0) {
        if (exp % 2 == 1) {
            result = (result * base) % mod; // Remove __syncthreads() here
        }
        exp /= 2;
        base = (base * base) % mod;
    }
    return result;
}

extern "C" __global__ void kernel_entry(unsigned long long *a, unsigned long long *e, unsigned long long *p, unsigned long long *result, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        result[idx] = mod_exp(a[idx], e[idx], p[idx]);
    }
}
