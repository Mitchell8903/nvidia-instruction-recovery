// task: AES-256 XTS decrypt N blocks (shared subkey K1, K2)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    char* __restrict__ ciphertext,
    char* __restrict__ plaintext,
    long long num_blocks,
    const char* __restrict__ K1,
    const char* __restrict__ K2) {

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int total_threads = blockDim.x * gridDim.x;

    for (long long block_id = bid; block_id < num_blocks; block_id += total_threads) {
        // Bounds check
        if (block_id >= num_blocks) break;

        // Load block key and tweak from global memory
        char key[32];
        char tweak[16];
        __builtin_memcpy(key, K1 + 32 * block_id, 32);
        __builtin_memcpy(tweak, K2 + 16 * block_id, 16);

        // Load block of ciphertext from global memory
        char block[16];
        __builtin_memcpy(block, ciphertext + 16 * block_id, 16);

        // AES-XTS decryption (simplified version for demonstration)
        for (int i = 0; i < 16; ++i) {
            block[i] ^= tweak[i];
            // Perform AES decryption on each byte
            // This is a placeholder for actual AES decryption logic
            // For simplicity, assume it's identity operation
            block[i] = ~block[i];
        }

        __syncthreads();  // Add synchronization barrier here

        // Store the decrypted block back to global memory
        __builtin_memcpy(plaintext + 16 * block_id, block, 16);
    }
}
