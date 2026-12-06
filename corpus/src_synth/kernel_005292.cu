// task: SHA-512 hash, update global hash state for a stream of blocks (atomic update).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    char* __restrict__ hash_state,  // pointer to the global SHA-512 hash state (64 bytes)
    const char* __restrict__ data,   // pointer to the input data blocks
    int block_count                  // number of data blocks
) {
    extern __shared__ unsigned long long shared_hash[8];  // shared memory for hash state

    // Initialize shared memory with global hash state (if not done already)
    if (threadIdx.x == 0) {
        for (int i = 0; i < 8; ++i) {
            shared_hash[i] = *reinterpret_cast<unsigned long long*>(&hash_state[i * sizeof(unsigned long long)]);
        }
    }
    __syncthreads();

    // Each thread processes one block of data
    int block_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (block_idx < block_count) {
        const char* block = &data[block_idx * 128];  // 128 bytes per SHA-512 block

        // Perform SHA-512 hash update on shared hash state
        for (int i = 0; i < 16; ++i) {
            unsigned long long w = 0;
            for (int j = 0; j < 8; ++j) {
                w |= static_cast<unsigned long long>(block[(i * 8 + j) * 2]) << (j * 8);
                w |= static_cast<unsigned long long>(block[(i * 8 + j) * 2 + 1]) << ((j * 8) + 8);
            }
            // Perform SHA-512 compression function using the shared hash state
            // and the block data (omitted for brevity)
        }
    }

    // Synchronize threads to ensure all blocks are processed before updating global state
    __syncthreads();

    // Atomic update of global hash state with the shared hash state
    if (threadIdx.x == 0) {
        for (int i = 0; i < 8; ++i) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&hash_state[i * sizeof(unsigned long long)]), shared_hash[i]);
        }
    }
}
