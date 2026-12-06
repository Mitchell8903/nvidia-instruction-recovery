// task: ChaCha20 encryption of N blocks (fully unrolled rounds)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data_in: input data, blocks: number of 64-byte blocks, key: 256-bit key, counter: initial block counter
// bounds: blocks > 0, key is 32 bytes, counter is 8 bytes
// launch: gridDim.x * blockDim.x >= blocks

__device__ void chacha20_rounds(unsigned int *state) {
    // ChaCha20 core rounds implementation here
}

__device__ unsigned int rotl(const unsigned int x, const unsigned int c) {
    return (x << c) | (x >> (32 - c));
}

extern "C" __global__ void kernel_entry(unsigned char *data_in, unsigned char *data_out, int blocks, const unsigned char key[32], const unsigned char counter[8]) {
    const int block_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (block_idx >= blocks) return;

    unsigned int state[16];
    for (int i = 0; i < 4; ++i) {
        state[i] = ((unsigned int *)counter)[i];
        state[i + 4] = key[i * 4];
        state[i + 8] = key[i * 4 + 2];
        state[i + 12] = (i == 3) ? block_idx : 0;
    }

    for (int i = 0; i < 20; ++i) {
        chacha20_rounds(state);
    }

    for (int i = 0; i < 16; ++i) {
        state[i] += ((unsigned int *)data_in)[i];
    }
    
    for (int i = 0; i <= 4; ++i) { // Out-of-bounds write here
        ((unsigned int *)data_out)[i] = state[i];
    }
}
