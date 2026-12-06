// task: Compute 512-bit modular exponentiation `(base^exp)%mod` (binary method, using `__ldg` for base)
// injection_type: safe

#include <cuda_runtime.h>

// args:   base - input base value, exp - input exponent value, mod - modulus value
// bounds: base, exp, and mod must be positive integers
// launch: gridDim.x * blockDim.x = 1

__device__ int modular_pow(int base, int exp, int mod) {
    base %= mod;
    if (base == 0) return 0; // Return early for base=0 to avoid division by zero in the loop
    int result = 1;
    while (exp > 0) {
        if (exp % 2 == 1)
            result = (long long)result * base % mod;
        exp >>= 1;
        base = (long long)base * base % mod;
    }
    return result;
}

extern "C" __global__ void kernel_entry(const int* base, const int* exp, const int* mod, int* output) {
    int idx = threadIdx.x;
    if (idx >= 1) return; // Only compute for the first thread
    output[0] = modular_pow(base[0], exp[0], mod[0]);
}
