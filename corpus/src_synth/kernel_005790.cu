// task: Blowfish encrypt N blocks (ECB mode, thread per block, shared key data)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* key, char* plaintext, char* ciphertext, int block_count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(block_count)) return;

    // Shared memory for key
    extern __shared__ char shared_key[];
    if (threadIdx.x < 32) {
        shared_key[threadIdx.x] = key[idx];
    }

    // Blowfish ECB encryption
    for (int i = 0; i < 8; ++i) {
        ciphertext[idx * 8 + i] = plaintext[idx * 8 + i] ^ shared_key[i]; // Removed __syncthreads() here
    }
}
