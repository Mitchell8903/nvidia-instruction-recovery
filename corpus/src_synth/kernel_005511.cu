// task: AES-256 XTS encrypt N blocks (shared subkey K1, K2)
// injection_type: waw_data_race

// args:   int *data - pointer to input data, char key[32] - 256-bit key, char iv[16] - initialization vector, long long n_blocks - number of blocks to encrypt
// bounds: n_blocks > 0, data is properly aligned for shared memory access
// launch: grid size (1), block size (128)

#include <cuda_runtime.h>

__device__ void xts_encrypt_block(char *data, char *key, char *iv, long long block_index) {
    // Implement AES-256 XTS encryption for a single block
    // Use key and iv as provided
}

extern "C" __global__ void kernel_entry(char *data, char key[32], char iv[16], long long n_blocks) {
    long long block_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (block_index < n_blocks) {
        data[block_index] = block_index;  // WAW race: multiple threads write to the same memory address
    }
}
