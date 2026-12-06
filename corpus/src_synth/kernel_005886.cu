// task: Batched 2048-bit modular exponentiation (m^e mod N) using unsigned int limbs and global memory.
// injection_type: war_data_race

#include <cuda_runtime.h>

#define LIMB_SIZE 32

// args:   m - base, e - exponent, N - modulus, result - output buffer
// bounds: m, e, N are positive integers; result is at least as large as N
// launch: grid-stride loop over all elements in the batch
extern "C" __global__ void kernel_entry(const unsigned int* m, const unsigned int* e, const unsigned int* N, unsigned int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x / 2) return; // Only process half of the elements

    unsigned int base[LIMB_SIZE];
    unsigned int exp[LIMB_SIZE];
    unsigned int mod[LIMB_SIZE];
    unsigned int res[LIMB_SIZE];

    for (int i = 0; i < LIMB_SIZE; ++i) {
        base[i] = m[idx * LIMB_SIZE + i];
        exp[i] = e[idx * LIMB_SIZE + i];
        mod[i] = N[idx * LIMB_SIZE + i];
    }

    // Modular exponentiation using square-and-multiply algorithm
    for (int i = 0; i < LIMB_SIZE; ++i) {
        res[i] = 1;
    }
    __syncthreads();

    for (int j = LIMB_SIZE - 1; j >= 0; --j) {
        unsigned int bit = exp[j] & 1;
        if (bit == 1) {
            for (int i = 0; i < LIMB_SIZE; ++i) {
                res[i] = (res[i] * base[i]) % mod[i];
            }
        }
        // Remove the syncthreads here
        for (int k = 0; k < LIMB_SIZE; ++k) {
            base[k] = (base[k] * base[k]) % mod[k];
        }
    }

    // Store the result
    for (int i = 0; i < LIMB_SIZE; ++i) {
        result[idx * LIMB_SIZE + i] = res[i];
    }
}
