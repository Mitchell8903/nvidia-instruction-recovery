// task: Salsa20 decryption N blocks (cooperative groups for managing output buffer)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data[output]: Pointer to the output buffer where decrypted data will be stored.
//         key[input]: Pointer to the 32-byte key used for decryption.
//         nonce[input]: Pointer to the 8-byte nonce used for decryption.
//         blocks[input]: Number of 64-byte blocks to decrypt.
// bounds: blocks > 0
// launch: cooperative groups must be enabled

extern "C" __global__ void kernel_entry(char* data, const char* key, const char* nonce, int blocks) {
    __shared__ char sh_mem[64];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(blocks * 64)) return;

    long long block_idx = idx / 64;
    long long offset = idx % 64;

    // Load nonce and key into shared memory
    if (threadIdx.x < 8) {
        sh_mem[threadIdx.x] = nonce[threadIdx.x];
    }
    if (threadIdx.x < 32) {
        sh_mem[8 + threadIdx.x] = key[threadIdx.x];
    }

    __syncthreads();

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) {  // Divergent condition based on threadIdx.x
        __syncthreads();
    }

    // Decrypt the block
    for (int i = 0; i < 64; i++) {
        data[idx] = data[idx] ^ sh_mem[offset + i];
        idx += blockDim.x;
    }
}
