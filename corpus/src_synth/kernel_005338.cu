// task: MD5 hash, constants (T table) from constant memory.
// injection_type: oob_write

#include <cuda_runtime.h>

const __device__ unsigned char T[64] = {
    0xd7, 0xa2, 0x89, 0xe1, 0xf3, 0xd8, 0xab, 0x50,
    0x9e, 0x5f, 0xb0, 0xc6, 0xf7, 0x24, 0xe3, 0xda,
    0x51, 0x0f, 0x4c, 0xa4, 0x92, 0x8e, 0xca, 0x3d,
    0x6a, 0x77, 0xb4, 0xd8, 0xc1, 0xaa, 0xe5, 0x7c,
    0x9f, 0xe0, 0xa1, 0x53, 0x6b, 0x1e, 0x24, 0x38,
    0x1a, 0xd4, 0x2d, 0xc3, 0x9d, 0xf7, 0xa1, 0x8d,
    0x6b, 0xa6, 0xe0, 0x1e, 0xcb, 0xb4, 0xd2, 0x76,
    0xe9, 0x5b, 0x8f, 0xb8, 0x5c, 0x0a, 0x4c, 0xa0
};

extern "C" __global__ void kernel_entry(unsigned char *input, unsigned char *output, int input_len) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= input_len) return;

    unsigned char block[16];
    for (int i = 0; i < 16; ++i) {
        if (global_id + i < input_len) {
            block[i] = input[global_id + i];
        } else {
            block[i] = 0;
        }
    }

    unsigned char hash[16];
    for (int i = 0; i < 16; ++i) {
        hash[i] = block[i];
    }

    // Placeholder for actual MD5 computation
    for (int j = 0; j < 64; ++j) {
        unsigned char t = T[j];
        // Perform MD5 operations using hash and t
        // ...
    }

    if (global_id < input_len / 16) {
        output[global_id * 16 + 1] = hash[0]; // Out-of-bounds write here
        // Copy other bytes of hash to output
        // ...
    }
}
