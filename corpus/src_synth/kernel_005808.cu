// task: SIMON-64/96 encryption of N blocks (warp-level processing)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ unsigned char simon_round(unsigned char x, unsigned char y) {
    return (x ^ ((y >> 7) | (y << 1)));
}

extern "C" __global__ void kernel_entry(char* __restrict__ input, char* __restrict__ output, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    unsigned char block[64];
    for (int i = 0; i < 64; ++i) {
        block[i] = input[idx * 64 + i];
    }

    unsigned char round_key[64] = {0};
    // Simulate key schedule (this is a placeholder)
    for (int i = 0; i < 64; ++i) {
        round_key[i] = idx % 256;
    }

    for (int r = 0; r < 32; ++r) {
        unsigned char temp = block[0];
        for (int j = 1; j < 64; ++j) {
            block[j - 1] = simon_round(block[j - 1], round_key[j]);
        }
        // WAW data race vulnerability: replace atomicAdd with a plain non-atomic write
        output[idx * 64 + 0] = temp;
    }

    for (int i = 0; i < 64; ++i) {
        output[idx * 64 + i] = block[i];
    }
}
