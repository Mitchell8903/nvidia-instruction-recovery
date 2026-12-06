// task: Batched 2048-bit modular exponentiation with a single warp handling one exponentiation.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ unsigned int modular_exponentiation(unsigned int base, unsigned int exponent, unsigned int modulus) {
    unsigned int result = 1;
    while (exponent > 0) {
        if (exponent % 2 == 1) {
            result = (result * base) % modulus;
        }
        exponent = exponent >> 1;
        base = (base * base) % modulus;
    }
    return result;
}

extern "C" __global__ void kernel_entry(const unsigned int* base, const unsigned int* exponent, unsigned int* result, unsigned int n_elements) {
    const unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n_elements) return;

    const unsigned int mod = 2048; // Fixed modulus for 2048-bit
    // Remove the conditional guard and replace atomicAdd with a plain write
    result[tid] = modular_exponentiation(base[tid], exponent[tid], mod); // Vulnerability introduced here
}
