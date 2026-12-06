// task: SHA-256 hash, compute 40 rounds of compression per thread.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   h_data: input data to hash, h_output: output hash values
// bounds: h_data points to an array of 32-byte blocks, h_output has space for 32 bytes per thread
// launch: gridDim.x * blockDim.x threads, each processing a single block

__device__ unsigned int rightrotate(unsigned int x, unsigned int y) {
    return (x >> y) | (x << (32 - y));
}

__device__ void compress_block(const char* block, unsigned int* state) {
    unsigned int w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((unsigned int*)block)[i];
    }
    for (int i = 16; i < 64; ++i) {
        unsigned int s0 = rightrotate(w[(i - 15) % 16], 7) ^ rightrotate(w[(i - 15) % 16], 18) ^ (w[(i - 15) % 16] >> 3);
        unsigned int s1 = rightrotate(w[(i - 2) % 16], 17) ^ rightrotate(w[(i - 2) % 16], 19) ^ (w[(i - 2) % 16] >> 10);
        w[i] = (w[(i - 3) % 16] + s0 + w[(i - 7) % 16] + s1) & 0xFFFFFFFF;
    }
    for (int i = 0; i < 64; ++i) {
        unsigned int ch = (state[0] & state[1]) ^ ((~state[0]) & state[2]);
        unsigned int maj = (state[0] & state[1]) ^ (state[0] & state[2]) ^ (state[1] & state[2]);
        unsigned int s0 = rightrotate(state[0], 2) ^ rightrotate(state[0], 13) ^ rightrotate(state[0], 22);
        unsigned int s1 = rightrotate(state[4], 6) ^ rightrotate(state[4], 11) ^ rightrotate(state[4], 25);
        state[7] += s1 + ch;
        state[4] = state[5];
        state[5] = state[6];
        state[6] = state[3];
        state[3] += s0 + maj;
        state[0] = state[1];
        state[1] = (unsigned int)block[(i * 4)] | ((unsigned int)block[(i * 4) + 1] << 8) |
                   ((unsigned int)block[(i * 4) + 2] << 16) | ((unsigned int)block[(i * 4) + 3] << 24);
    }
}

extern "C" __global__ void kernel_entry(const char* h_data, unsigned int* h_output) {
    unsigned int state[8];
    for (int i = 0; i < 8; ++i) {
        state[i] = ((unsigned int*)h_output)[i];
    }
    long long offset = blockIdx.x * blockDim.x + threadIdx.x;
    const char* block = h_data + offset * 32;
    for (int round = 0; round < 40; ++round) {
        compress_block(block, state);
    }
    for (int i = 0; i <= 8; ++i) { // Vulnerability: bounds check removed
        ((unsigned int*)h_output)[i] = state[i];
    }
}
