// task: Pack 64-bit dHash from 8x8 bit array using a lookup table for efficient bit concatenation
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   bits: input 8x8 bit array (char)
// bounds: bits is 8x8 char array, each value is either 0 or 1
// launch: grid stride loop, one thread per pixel, shared mem not used

__device__ unsigned long long pack_dHash(char* bits) {
    unsigned long long dhash = 0;
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            int index = i * 8 + j;
            dhash <<= 1;
            dhash |= bits[index];
        }
    }
    return dhash;
}

extern "C" __global__ void kernel_entry(char* bits, unsigned long long* output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 8 && y < 8) {
        char localBits[64];
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                localBits[i * 8 + j] = bits[(y + i) * 64 + x + j];
            }
        }

        unsigned long long dhash = pack_dHash(localBits);
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
        output[y * 8 + x] = dhash;
    }
}
