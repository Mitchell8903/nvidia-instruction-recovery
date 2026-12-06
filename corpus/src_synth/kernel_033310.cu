// task: Generate 384-bit random nonce for ECDH using AES-CTR DRBG (per thread, global memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

#define NONCE_SIZE 384 / 8

extern "C" __global__ void kernel_entry(char* nonce_buffer, const char* seed) {
    unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int block_size = blockDim.x * gridDim.x;

    // Each thread generates one 384-bit nonce
    for (unsigned int i = tid; i < NONCE_SIZE * block_size; i += block_size) {
        unsigned long long index = (unsigned long long)i / 16;
        unsigned short offset = static_cast<unsigned short>(i % 16);

        // Load 128-bit seed
        __shared__ char shared_seed[16];
        if (threadIdx.x == 0) {
            for (int j = 0; j < 16; ++j) {
                shared_seed[j] = seed[index * 16 + j];
            }
        }

        // Generate nonce using AES-CTR DRBG
        unsigned char block[16];
        unsigned char key[16] = {0}; // Key is zero for simplicity, should be properly set in practice

        // AES-CTR mode: counter + key
        memcpy(block, shared_seed, 8);
        memcpy(block + 8, &offset, 2);

        // Simulate AES encryption (in reality, use a proper AES library)
        for (int j = 0; j < 16; ++j) {
            block[j] ^= key[j];
        }

        // Store nonce
        if (i >= NONCE_SIZE * tid && i < NONCE_SIZE * (tid + 1)) {
            memcpy(nonce_buffer + i, block, 16);
        }
    }
}
