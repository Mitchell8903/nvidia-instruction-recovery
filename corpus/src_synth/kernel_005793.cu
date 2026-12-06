// task: Twofish encrypt single 128-bit block (global key-dependent S-boxes)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_block: Pointer to the 16-byte input block
// bounds: input_block points to a valid memory location of size 16 bytes
// launch: One thread per 128-bit block

__device__ unsigned int sbox[256] = {
    /* S-box values */
};

__device__ unsigned int rotl(unsigned int value, unsigned char shift) {
    return (value << shift) | (value >> (32 - shift));
}

__device__ unsigned int feistel_round(unsigned int left, unsigned int right, unsigned int key) {
    return left ^ rotl(sbox[(right & 0xff) + ((key >> 8) & 0xff)], (right >> 16) & 0x1f);
}

extern "C" __global__ void kernel_entry(unsigned char *input_block, unsigned char *output_block, const unsigned int *keys) {
    unsigned long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 16) return;

    unsigned int left = *(unsigned int *)&input_block[idx];
    unsigned int right = *(unsigned int *)&input_block[idx + 4];
    unsigned int key = keys[threadIdx.x];

    for (int round = 0; round < 32; ++round) {
        unsigned int temp = right;
        right = left ^ feistel_round(left, right, key);
        left = temp;
        key += keys[round + 1];
    }

    *(unsigned int *)&output_block[idx] = right;
    *(unsigned int *)&output_block[idx + 4] = left;
}
