// task: Compute 128-bit modular exponentiation `(base^exp)%mod` (binary method, `unsigned int`, in-place)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ unsigned int mod_exp(unsigned int base, unsigned long long exp, unsigned int mod) {
    unsigned int result = 1;
    while (exp > 0) {
        if (exp % 2 == 1) {
            result = ((long long)result * base) % mod;
        }
        base = ((long long)base * base) % mod;
        exp /= 2;
    }
    return result;
}

extern "C" __global__ void kernel_entry(unsigned int* bases, unsigned long long* exponents, unsigned int* mods, unsigned int* results, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    unsigned int base = bases[idx];
    unsigned long long exp = exponents[idx];
    unsigned int mod = mods[idx];

    results[idx] = mod_exp(base, exp + 1, mod); // Out-of-bounds read: increment exp by 1
}
