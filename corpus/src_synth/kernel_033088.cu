// task: Compute 512-bit modular exponentiation `(base^exp)%mod` using right-to-left binary method
// injection_type: safe

#include <cuda_runtime.h>

// args:   base (int), exp (unsigned long long), mod (int)
// bounds: base and mod are in [1, 2^31-1], exp is non-negative
// launch: grid-stride loop over multiple blocks to handle large exponents

__device__ int modular_mult(int a, int b, int mod) {
    int result = 0;
    for (int i = 0; i < 512; ++i) {
        if ((a & (1 << i)) != 0) {
            result = (result + b) % mod;
        }
        a = (a << 1) % mod;
    }
    return result;
}

extern "C" __global__ void kernel_entry(int* base, unsigned long long* exp, int* mod, int* result) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const unsigned long long total_exps = gridDim.x * blockDim.x;

    for (unsigned long long i = tid; i < *exp; i += total_exps) {
        *result = modular_mult(*base, *result, *mod);
    }
}
