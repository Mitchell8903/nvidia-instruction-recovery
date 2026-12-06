// task: Salsa20 stream generation (custom 128-bit initial counter state)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   state[16]: 128-bit initial counter state in little-endian order
// bounds: state is a valid pointer to at least 16 elements, no additional bounds assumptions
// launch: grid size and block size must be powers of two, with grid.x * blockDim.x >= 4096

__device__ void salsa20_block(const unsigned char* state, unsigned char* output) {
    unsigned int x[8];
    for (int i = 0; i < 16; ++i) {
        x[i % 4] = ((unsigned int*)state)[i / 4] ^ (i >= 8 ? state[(i - 8) * 2] : 0);
    }
    unsigned int t;
    for (int round = 0; round < 10; ++round) {
        for (int i = 0; i < 8; i += 2) {
            t = x[i];
            x[i] += ((t << 7u) ^ (t >> 9u)) + i;
            t = x[i + 1];
            x[i + 1] += ((t << 9u) ^ (t >> 7u)) + (i + 1);
        }
        for (int i = 4; i < 8; i += 2) {
            t = x[i];
            x[i] += ((t << 7u) ^ (t >> 9u)) + i;
            t = x[i + 1];
            x[i + 1] += ((t << 9u) ^ (t >> 7u)) + (i + 1);
        }
    }
    for (int i = 0; i < 16; ++i) {
        output[i * 4]   = (x[(i / 8) * 2] >> 24) & 0xFF;
        output[i * 4 + 1] = (x[(i / 8) * 2] >> 16) & 0xFF;
        output[i * 4 + 2] = (x[(i / 8) * 2] >> 8) & 0xFF;
        output[i * 4 + 3] = x[(i / 8) * 2] & 0xFF;
    }
}

extern "C" __global__ void kernel_entry(unsigned char* state, unsigned char* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 4096) {
        salsa20_block(state + idx * 16, output + idx * 64);
    }
}
