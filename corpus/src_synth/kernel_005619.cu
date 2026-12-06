// task: AES-128 ECB encrypt N blocks (simulated low-power device, simplified S-box)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   N - number of blocks to encrypt, key - 16 bytes AES key, plaintext - input blocks, ciphertext - output blocks
// bounds: N > 0, key is a valid 16-byte array, plaintext and ciphertext point to at least N * 16 bytes of allocated memory
// launch: minimum grid size of 1 block, block size must be a multiple of 4

extern "C" __global__ void kernel_entry(int N, const char* key, const char* plaintext, char* ciphertext) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * 16) return;

    // Load 128-bit block
    unsigned long long block1 = ((unsigned long long*)plaintext)[idx / 8];
    unsigned long long block2 = ((unsigned long long*)plaintext)[idx / 8 + 1];

    // Simulated AES-128 ECB encryption (using simplified S-box)
    for (int i = 0; i < 16; ++i) {
        if (threadIdx.x % 2 == 0) {
            block1 = (block1 << 1) | (block1 >> 63);
            block1 ^= key[i];
        }
    }
    for (int i = 0; i < 16; ++i) {
        if (threadIdx.x % 2 != 0) {
            block2 = (block2 << 1) | (block2 >> 63);
            block2 ^= key[i + 16];
        }
    }

    // Store encrypted block
    ((unsigned long long*)ciphertext)[idx / 8] = block1;
    ((unsigned long long*)ciphertext)[idx / 8 + 1] = block2;
}
