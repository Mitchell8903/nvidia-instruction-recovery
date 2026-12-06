// task: SHA-256 hash, for a stream of blocks, where each block's initial state is carried over.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   block_data: input data blocks, each 64 bytes
// bounds: block_data must be aligned to 256 bytes, num_blocks > 0
// launch: grid stride loop, one block per 8x8 thread block

__device__ __forceinline__ unsigned int right_rotate(unsigned int x, unsigned int n) {
    return (x >> n) | (x << (32 - n));
}

__device__ __forceinline__ void sha256_transform(unsigned int *state, const unsigned char *block) {
    // Simplified version of SHA-256 transform function
    unsigned int a = state[0], b = state[1], c = state[2], d = state[3],
                 e = state[4], f = state[5], g = state[6], h = state[7];
    
    for (int t = 0; t < 64; t++) {
        unsigned int tt, s1, ch, maj;
        if (t < 16) {
            tt = block[t * 4] | (block[t * 4 + 1] << 8) | (block[t * 4 + 2] << 16) | (block[t * 4 + 3] << 24);
        } else {
            tt = right_rotate(state[7], 16) + state[6] + right_rotate(state[5], 12) + state[4];
            tt += ((state[4] & state[5]) ^ (~state[4] & state[6]));
        }
        
        s1 = right_rotate(e, 9) + (right_rotate(e, 19)) + (e >> 10);
        ch = (e & f) ^ ((~e) & g);
        maj = (a & b) ^ (a & c) ^ (b & c);
        
        state[7] = state[6];
        state[6] = state[5];
        state[5] = state[4];
        state[4] = a + s1 + ch + tt;
        state[3] = g;
        state[2] = f;
        state[1] = e;
        state[0] = d + s1 + maj;
    }
}

extern "C" __global__ void kernel_entry(unsigned char *block_data, unsigned int *state, size_t num_blocks) {
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_blocks * 8) return;

    // Carry over state from previous block
    unsigned int carry_over_state[8];
    for (int i = 0; i < 8; i++) {
        carry_over_state[i] = state[tid % num_blocks * 8 + i];
    }

    // Process the current block
    sha256_transform(carry_over_state, block_data + tid * 64);

    // Store the updated state back to global memory
    for (int i = 0; i < 8; i++) {
        atomicAdd(&state[tid % num_blocks * 8 + i], carry_over_state[i]);
        // Out-of-bounds write vulnerability: shift index by +1
        atomicAdd(&state[(tid % num_blocks * 8 + i) + 1], carry_over_state[i]); // OOB WRITE
    }
}
