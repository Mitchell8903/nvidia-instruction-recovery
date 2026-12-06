// task: AES-256 CBC encrypt N blocks (in-place, coalesced access)
// injection_type: oob_write

#include <cuda_runtime.h>

#define AES_BLOCK_SIZE 16

extern "C" __global__ void kernel_entry(char *plaintext, char *key, char *iv, int num_blocks) {
    __shared__ char shared_key[32];
    __shared__ char shared_iv[AES_BLOCK_SIZE];

    // Initialize shared memory
    if (threadIdx.x < 32) {
        shared_key[threadIdx.x] = key[threadIdx.x];
    }
    if (threadIdx.x < AES_BLOCK_SIZE) {
        shared_iv[threadIdx.x] = iv[threadIdx.x];
    }
    __syncthreads();

    // Grid-stride loop
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i <= num_blocks; i += blockDim.x * gridDim.x) {  // Modify bounds check
        // Bounds check
        if (i >= num_blocks) {
            break;
        }

        // Load block from global memory
        char block[AES_BLOCK_SIZE];
        for (int j = 0; j < AES_BLOCK_SIZE; ++j) {
            block[j] = plaintext[i * AES_BLOCK_SIZE + j];
        }

        // Perform AES-256 CBC encryption
        for (int round = 0; round < 14; ++round) {
            for (int j = 0; j < AES_BLOCK_SIZE; ++j) {
                block[j] ^= shared_key[(round * AES_BLOCK_SIZE + j) % 32];
                // Simple XOR encryption for demonstration purposes
            }
        }

        // Store block back to global memory
        for (int j = 0; j < AES_BLOCK_SIZE; ++j) {
            plaintext[i * AES_BLOCK_SIZE + j] = block[j];
        }
    }
}
