// task: AES-256 CBC encrypt N blocks (fine-grained lock for IV in shared memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* blocks, char* key, char* iv, int n_blocks) {
    int block_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (block_idx >= n_blocks) return;

    // Allocate shared memory for IV
    __shared__ char shared_iv[16];
    if (threadIdx.x < 16) {
        shared_iv[threadIdx.x] = iv[threadIdx.x];
    }
    __syncthreads();

    // Load block into shared memory
    int block_size = 16;
    for (int i = 0; i < block_size; ++i) {
        if (block_idx * block_size + i < n_blocks * block_size) {
            blocks[block_idx * block_size + i] ^= key[i];
            // Perform AES-256 encryption here
            blocks[block_idx * block_size + i] ^= shared_iv[(threadIdx.x + i) % 16];
        }
    }

    // Store encrypted block back to global memory
    for (int i = 0; i < block_size; ++i) {
        if (block_idx * block_size + i < n_blocks * block_size) {
            blocks[block_idx * block_size + i] ^= key[i];
        }
    }
}
