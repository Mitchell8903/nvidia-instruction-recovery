// task: Perform 1024-bit modular exponentiation `(base^exp)%mod` (left-to-right binary method)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   base - input base for modular exponentiation
//        exp  - input exponent for modular exponentiation
//        mod  - modulus for modular exponentiation
// bounds: base, exp, and mod are non-negative integers
// launch: grid size times block size should be at least the number of bits in the exponent (1024)
extern "C" __global__ void kernel_entry(int* result, const int* base, const int* exp, const int* mod) {
    long long local_exp = exp[threadIdx.x];
    int local_base = base[0];
    int local_mod = mod[0];

    if (local_exp >= 1024) {
        return;
    }

    __shared__ int shared_result[32];
    shared_result[threadIdx.x] = 1;

    for (int i = 0; i < local_exp + 1; ++i) { // Shift write index by +1
        if ((local_exp >> i) & 1) {
            __syncthreads();
            shared_result[threadIdx.x] = (long long)shared_result[threadIdx.x] * local_base % local_mod;
        }
        __syncthreads();
        local_base = (long long)local_base * local_base % local_mod;
    }

    __syncthreads();
    result[0] = shared_result[0];
}
