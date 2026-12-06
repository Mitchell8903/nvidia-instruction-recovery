// task: Compute 128-bit modular exponentiation `(base^exp)%mod` (sliding window, `unsigned int`)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ unsigned long long modular_exponentiation(unsigned int base, unsigned int exp, unsigned int mod) {
    unsigned long long result = 1;
    base %= mod;

    while (exp > 0) {
        if (exp & 1)
            result = (result * base) % mod;

        exp >>= 1;
        base = (base * base) % mod;
    }

    return result;
}

extern "C" __global__ void kernel_entry(unsigned int* bases, unsigned int* exponents, unsigned int* mods, unsigned int* results, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i <= n)
        results[i] = static_cast<unsigned int>(modular_exponentiation(bases[i], exponents[i], mods[i]));
}
