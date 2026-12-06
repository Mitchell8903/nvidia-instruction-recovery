// task: Perform batched 1024-bit modular exponentiation (one per block, sliding window)
// injection_type: safe

#include <cuda_runtime.h>

// args:   base - pointer to the base numbers array (int64_t)
//        exponent - pointer to the exponent numbers array (int64_t)
//        modulus - pointer to the modulus number (int64_t)
//        result - pointer to the result numbers array (int64_t)
// bounds: base and exponent arrays have at least 1024 elements
// launch: one block per 1024-bit operation, with 1 thread per element

__device__ int64_t modExp(int64_t base, int64_t exponent, int64_t modulus) {
    int64_t result = 1;
    while (exponent > 0) {
        if (exponent % 2 == 1) {
            result = (result * base) % modulus;
        }
        exponent = exponent >> 1;
        base = (base * base) % modulus;
    }
    return result;
}

extern "C" __global__ void kernel_entry(const int64_t* base, const int64_t* exponent, const int64_t* modulus, int64_t* result) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < 1024) {
        result[tid] = modExp(base[tid], exponent[tid], modulus[0]);
    }
}
