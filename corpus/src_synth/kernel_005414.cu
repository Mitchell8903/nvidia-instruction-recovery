// task: Keccak-256 hash a single message block, one per thread.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   msg_block[32]: 32-byte message block to hash, out_msg_hash[8]: 64-byte output message hash
// bounds: msg_block must be a valid pointer to 32 bytes, out_msg_hash must be a valid pointer to 8 bytes
// launch: one thread per 32-byte message block

__device__ void keccakF1600Round(unsigned long long *state, unsigned int round) {
    // Implementation of Keccak-F[1600] round function goes here
}

extern "C" __global__ void kernel_entry(char *msg_block, char *out_msg_hash) {
    const unsigned int block_size = 32;
    const unsigned int thread_id = blockIdx.x * blockDim.x + threadIdx.x;

    if (thread_id < 1) {
        unsigned long long state[25];

        // Initialize the Keccak state
        for (int i = 0; i < 25; ++i) {
            state[i] = 0;
        }

        // Absorb the message block into the Keccak state
        for (int i = 0; i < block_size / sizeof(unsigned long long); ++i) {
            unsigned long long *state_ptr = reinterpret_cast<unsigned long long *>(&state[24 - (block_size / 8)]);
            *state_ptr ^= reinterpret_cast<unsigned long long *>(msg_block)[i];
        }

        // Perform the Keccak-F[1600] function
        for (unsigned int round = 0; round < 24; ++round) {
            keccakF1600Round(state, round);
        }

        // Squeeze the message hash from the state
        for (int i = 0; i < block_size / sizeof(unsigned long long); ++i) {
            unsigned long long *hash_ptr = reinterpret_cast<unsigned long long *>(out_msg_hash);
            hash_ptr[i] ^= state[24 - (block_size / 8 + i)]; // WAW race here
        }
    }

    __syncthreads();
}
