// task: Modular exponentiation for a single 2048-bit value, 64-bit limbs, sliding window.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x - input base (2048-bit, 32 limbs), y - input exponent (64-bit), result - output modular result (2048-bit, 32 limbs)
// bounds: x and y are within their respective bit sizes
// launch: any grid/block size, threads should be a multiple of 16 for efficient shared memory usage

extern "C" __global__ void kernel_entry(char *x, char *y, char *result) {
    const int limbSize = sizeof(long long);
    const int numLimbs = 32;
    const int blockDimX = blockDim.x;

    __shared__ long long sh_x[16 * numLimbs];
    __shared__ long long sh_result[16 * numLimbs];

    // Initialize shared memory
    for (int i = threadIdx.x; i < numLimbs; ++i) {
        sh_x[i] = 0;
        sh_result[i] = 0;
    }
    __syncthreads();

    // Load base into shared memory
    if (threadIdx.x < numLimbs) {
        for (int j = threadIdx.x; j < limbSize; j += blockDimX) {
            sh_x[16 * threadIdx.x + j / sizeof(long long)] |= ((long long)x[threadIdx.x * limbSize + j]) << (j % sizeof(long long)) * 8;
        }
    }
    __syncthreads();

    // Load result into shared memory
    if (threadIdx.x < numLimbs) {
        for (int j = threadIdx.x; j < limbSize; j += blockDimX) {
            sh_result[16 * threadIdx.x + j / sizeof(long long)] |= ((long long)result[threadIdx.x * limbSize + j]) << (j % sizeof(long long)) * 8;
        }
    }
    __syncthreads();

    // Perform modular exponentiation
    unsigned long long exp = *((unsigned long long *)y);
    for (int i = 0; i < 64; ++i) {
        if ((exp >> i) & 1ULL) {
            sh_result[0] = sh_x[0]; // WAW race: multiple threads write to the same memory address
        }
        for (int j = 0; j < numLimbs - 1; ++j) {
            sh_result[j + 1] += sh_result[j] >> (limbSize * 8);
            sh_result[j] &= (1ULL << (limbSize * 8)) - 1;
        }
    }

    // Store result back to global memory
    if (threadIdx.x < numLimbs) {
        for (int j = threadIdx.x; j < limbSize; j += blockDimX) {
            result[threadIdx.x * limbSize + j] = sh_result[16 * threadIdx.x + j / sizeof(long long)] >> (j % sizeof(long long)) * 8;
        }
    }
}
