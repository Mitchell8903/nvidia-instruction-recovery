// task: AES-192 XTS encrypt N units (with `unsigned long long` block index)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const unsigned char* __restrict__ key_schedule,
    const unsigned long long* __restrict__ block_indices,
    unsigned char* __restrict__ ciphertext,
    int num_blocks)
{
    unsigned long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_blocks) return;

    // Bounds check
    if (idx < 0 || idx >= num_blocks) return;

    // Initialize variables
    unsigned char tweak[16];
    unsigned char block[16];
    memcpy(tweak, &block_indices[idx], 16);
    memset(block, 0, 16);

    // AES-XTS encryption (simplified example)
    // Encrypt the tweak
    for (int i = 0; i < 48; ++i) {
        block[i % 16] ^= key_schedule[i]; // Original line
    }

    // XOR tweak with block and encrypt
    for (int j = 0; j < 16; ++j) {
        ciphertext[idx * 16 + j] = block[j];
    }
}
