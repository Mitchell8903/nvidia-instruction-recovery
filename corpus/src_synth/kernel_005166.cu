// task: SHA-256 message schedule generation (W array) for one 512-bit block per thread.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ void scheduleW(char* messageBlock, int* W) {
    __shared__ char sharedMessageBlock[64];
    for (int i = threadIdx.x; i < 64; i += blockDim.x) {
        sharedMessageBlock[i] = messageBlock[i];
    }

    for (int t = 16; t <= 63; ++t) {
        int s0 = W[t - 15] << 7 ^ W[t - 15] >> 9 ^ W[t - 15] >> 18;
        int s1 = W[t - 2] << 17 ^ W[t - 2] >> 16 ^ W[t - 2] >> 10;
        W[t] = W[t - 16] + s0 + W[t - 7] + s1;
    }
}

extern "C" __global__ void kernel_entry(char* messageBlocks, int* W) {
    int blockIndex = blockIdx.x * blockDim.x + threadIdx.x;
    scheduleW(messageBlocks + blockIndex * 64, W + blockIndex * 64);
}
