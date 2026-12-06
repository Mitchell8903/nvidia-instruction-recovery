// task: AES-128 decrypt N blocks (dynamic key schedule, per-block)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const char* key, 
    const char* input, 
    char* output, 
    int num_blocks) {
    
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_blocks) return;

    // AES-128 block size
    const int block_size = 16;
    __shared__ char shared_block[block_size];

    // Load input block into shared memory
    for (int i = 0; i < block_size; ++i) {
        if (idx * block_size + i < num_blocks * block_size) {
            shared_block[i] = input[idx * block_size + i];
        } else {
            shared_block[i] = 0;
        }
    }

    __syncthreads();

    // AES-128 decryption (simplified for illustration)
    for (int round = 14; round >= 1; --round) {
        for (int i = 0; i < block_size / 4; ++i) {
            char temp = shared_block[i * 4];
            shared_block[i * 4] = shared_block[(i + 3) * 4] ^ __shfl_xor_sync(0xFFFFFFFF, shared_block[(i + 2) * 4], i);
            shared_block[(i + 2) * 4] ^= temp;
        }
    }

    // Add round key
    for (int i = 0; i < block_size / 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            shared_block[i * 4 + j] ^= key[idx * block_size / 4 + i * 4 + j];
        }
    }

    // Write output block
    for (int i = 0; i < block_size; ++i) {
        if (idx * block_size + i < num_blocks * block_size) {
            // WAW data race vulnerability: remove atomic operation
            output[idx * block_size + i] = shared_block[i];
        }
    }
}
