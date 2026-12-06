// task: Batched big integer bitwise AND (A & B) for 1024-bit values.
// injection_type: war_data_race

#include <cuda_runtime.h>

#define WORD_SIZE 32
#define WORDS_PER_BLOCK 64

__device__ __forceinline__ unsigned int and_word(unsigned int a, unsigned int b) {
    return a & b;
}

extern "C" __global__ void kernel_entry(unsigned int* A, unsigned int* B, unsigned int* C, int num_elements) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements / WORD_SIZE) return;

    __shared__ unsigned int sA[WORDS_PER_BLOCK];
    __shared__ unsigned int sB[WORDS_PER_BLOCK];

    unsigned int global_idx = idx * WORD_SIZE;
    sA[threadIdx.x] = A[global_idx + threadIdx.x];
    sB[threadIdx.x] = B[global_idx + threadIdx.x];

    // Removed syncthreads() to introduce WAR race
    // __syncthreads();

    for (int i = 0; i < WORD_SIZE; ++i) {
        C[global_idx + i] = and_word(sA[i], sB[i]);
    }
}
