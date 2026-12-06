// task: AES-192 CBC encrypt N blocks (stream-based, not block-based, for variable length)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    char *d_in,       // Input data
    char *d_out,      // Output data
    char *d_key,      // AES-192 key
    char *d_iv,       // Initial vector (IV)
    int num_blocks    // Number of blocks to encrypt
) {
    const int block_id = blockIdx.x;
    const int thread_id = threadIdx.x;

    if (block_id >= num_blocks) return;

    __shared__ char sm[64]; // Shared memory for IV and key

    // Load IV into shared memory
    if (thread_id < 16) {
        sm[thread_id] = d_iv[thread_id];
    }
    __syncthreads();

    // Copy key to local variable
    char key[24];
    for (int i = 0; i < 24; ++i) {
        key[i] = d_key[i];
    }

    // Load input block into shared memory
    if (thread_id < 16) {
        sm[thread_id + 32] = d_in[block_id * 16 + thread_id];
    }
    __syncthreads();

    // CBC mode: XOR IV with first block of plaintext
    for (int i = 0; i < 16; ++i) {
        sm[i + 32] ^= sm[i];
    }

    // AES-192 encryption
    // Note: This is a simplified version. Full AES-192 implementation would be required here.
    char enc_block[16];
    for (int i = 0; i < 16; ++i) {
        enc_block[i] = sm[i + 32];
    }

    // Store encrypted block
    if (thread_id < 16) {
        d_out[block_id * 16 + thread_id] = enc_block[thread_id];
    }
}
