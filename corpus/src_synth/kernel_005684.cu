// task: ChaCha20 decryption of N blocks (fully unrolled rounds)
// injection_type: safe

#include <cuda_runtime.h>

// args:   blocks: Pointer to input data, key: ChaCha20 key, iv: ChaCha20 IV
// bounds: blocks points to at least N * 64 bytes of valid memory
// launch: grid size and block size must be such that the total number of threads is a multiple of 8

extern "C" __global__ void kernel_entry(char* blocks, const char* key, const char* iv) {
    // Constants for ChaCha20
    const int rounds = 20;
    const int bytes_per_block = 64;

    long long block_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (block_index >= gridDim.x * blockDim.x / 8 * 8) return; // Ensure multiple of 8

    __shared__ char shared_block[bytes_per_block];
    __shared__ char shared_key[64];
    __shared__ char shared_iv[12];

    int i = threadIdx.x % 4;
    if (threadIdx.x < bytes_per_block) {
        shared_block[threadIdx.x] = blocks[block_index * bytes_per_block + threadIdx.x];
    }
    if (threadIdx.x < 64) {
        shared_key[threadIdx.x] = key[i * 16 + threadIdx.x];
    }
    if (threadIdx.x < 12) {
        shared_iv[threadIdx.x] = iv[threadIdx.x];
    }

    __syncthreads();

    char* x = shared_block;
    char* k = shared_key;
    char* n = shared_iv;

    for (int r = 0; r < rounds; ++r) {
        for (int i = 0; i < bytes_per_block; i += 8) {
            // ChaCha20 quarter round
            x[i + 4] ^= k[0];
            x[i + 1] ^= k[5];
            x[i + 2] ^= k[10];
            x[i + 3] ^= k[15];

            x[i + 0] ^= k[4];
            x[i + 7] ^= k[9];
            x[i + 5] ^= k[14];
            x[i + 6] ^= k[3];

            x[i + 4] += (x[i + 1] << 8) | ((unsigned char)x[i]);
            x[i + 0] += (x[i + 3] << 8) | ((unsigned char)x[i + 2]);

            x[i + 5] ^= k[1];
            x[i + 4] ^= k[6];
            x[i + 7] ^= k[11];
            x[i + 6] ^= k[0];

            x[i + 3] ^= k[5];
            x[i + 2] ^= k[10];
            x[i + 1] ^= k[15];
            x[i + 0] ^= k[4];

            x[i + 7] += (x[i + 4] << 8) | ((unsigned char)x[i + 3]);
            x[i + 6] += (x[i + 5] << 8) | ((unsigned char)x[i + 4]);

            k += 16;
        }
    }

    __syncthreads();

    if (threadIdx.x < bytes_per_block) {
        blocks[block_index * bytes_per_block + threadIdx.x] = x[threadIdx.x];
    }
}
