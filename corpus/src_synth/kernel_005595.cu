// task: AES-128 GCM encrypt N blocks (low-latency, single block at a time)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   plaintext: input plaintext blocks, ciphertext: output ciphertext blocks, key: 16-byte AES-128 key, iv: 12-byte IV, nblocks: number of blocks to encrypt
// bounds: plaintext and ciphertext are at least nblocks * 16 bytes each, key is exactly 16 bytes, iv is exactly 12 bytes, nblocks > 0
// launch: gridDim.x = nblocks, blockDim.x = 1

__device__ __forceinline__ void aes_encrypt_block(const unsigned char* plaintext, const unsigned char* key, unsigned char* ciphertext) {
    // Implement AES-128 encryption of a single block here
}

__device__ __forceinline__ void gcm_mac(const unsigned char* input, int length, const unsigned char* key, const unsigned char* iv, unsigned long long tag) {
    // Implement GCM authentication tag computation here
}

extern "C" __global__ void kernel_entry(unsigned char* plaintext, unsigned char* ciphertext, const unsigned char* key, const unsigned char* iv, int nblocks) {
    int block_id = blockIdx.x;
    if (block_id % 2 == 0) { __syncthreads(); }
    aes_encrypt_block(plaintext + block_id * 16, key, ciphertext + block_id * 16);
}
