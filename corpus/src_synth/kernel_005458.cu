// task: AES-192 ECB decrypt N blocks (shared key schedule, out-of-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* __restrict__ ciphertext, char* __restrict__ plaintext, const char* __restrict__ key_schedule, int num_blocks) {
    int block_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (block_idx >= num_blocks) return;

    // Load key schedule into shared memory
    __shared__ char shared_key_schedule[24];
    if (threadIdx.x < 24) {
        shared_key_schedule[threadIdx.x] = key_schedule[block_idx * 24 + threadIdx.x];
    }
    __syncthreads();

    int n = 10; // Change this value to introduce divergence
    if (threadIdx.x < n) {
        __syncthreads(); // Introduce barrier divergence
    }

    // AES-192 ECB decryption
    for (int i = 0; i < 16; ++i) {
        plaintext[block_idx * 16 + i] = ciphertext[block_idx * 16 + i] ^ shared_key_schedule[15 - i];
    }
}
