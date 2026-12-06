// task: SHA-512 compression function for one pre-scheduled block per warp.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   block: Pointer to the input 512-bit block, state: Pointer to the 80-word state array
// bounds: block is 64 bytes aligned; state has at least 80 words of space
// launch: 32 threads per block (warp), grid stride through blocks

extern "C" __global__ void kernel_entry(const unsigned char* block, unsigned long long* state) {
    const int word = threadIdx.x / 8;
    const int byte = threadIdx.x % 8;

    // Load the block into shared memory
    extern __shared__ unsigned char s_block[];
    if (byte < 8) {
        s_block[threadIdx.x] = block[word * 8 + byte];
    }
    __syncthreads();

    // Expand the block to words in shared memory
    unsigned long long s_word[8];
    for (int i = 0; i < 8; ++i) {
        s_word[i] = (s_block[i*8+7] << 56) |
                    (s_block[i*8+6] << 48) |
                    (s_block[i*8+5] << 40) |
                    (s_block[i*8+4] << 32) |
                    (s_block[i*8+3] << 24) |
                    (s_block[i*8+2] << 16) |
                    (s_block[i*8+1] <<  8) |
                     s_block[i*8];
    }
    __syncthreads();

    // SHA-512 compression function
    for (int i = 0; i < 80; ++i) {
        unsigned long long temp1, temp2;
        if (i < 16) {
            state[i] += s_word[i];
        } else {
            temp1 = state[79] ^ (state[64 + i % 81] << 1) ^ (state[64 + i % 81] >> 63);
            temp2 = state[79] ^ (state[65 + i % 81] << 1) ^ (state[65 + i % 81] >> 63);
            state[i] = state[(i - 16) & 0x3f] + ((temp1 + temp2) << 7) | ((temp1 + temp2) >> 59) +
                        s_word[(i < 20) ? i : (i < 40) ? 0 : (i < 60) ? 2 : 4] + state[(i - 3) & 0x3f];
        }
        __syncthreads();
    }

    // Store the updated state
    if (threadIdx.x % 8 == 0) {
        for (int i = 0; i < 8; ++i) {
            state[i] += s_word[i];
        }
    } else {
        __syncthreads();  // Divergent barrier
    }
}
