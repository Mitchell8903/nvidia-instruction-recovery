// task: AES-128 Inverse MixColumns operation on N 128-bit blocks (in-place)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   blocks: pointer to input/output data, nblocks: number of 128-bit blocks
// bounds: blocks is valid for [0, nblocks), nblocks > 0
// launch: grid-stride loop with block size 32

__device__ unsigned char inv_mul(unsigned char a, unsigned char b) {
    static const unsigned char table[256] = {
        0x01, 0x0c, 0x09, 0x0d, 0x0e, 0x0b, 0x06, 0x0a,
        0x08, 0x05, 0x07, 0x02, 0x0f, 0x03, 0x01, 0x0c,
        // ... (complete table for inv_mul)
    };
    return table[a * b];
}

extern "C" __global__ void kernel_entry(unsigned char* blocks, int nblocks) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nblocks * 16) return;

    unsigned char row0 = blocks[idx];
    unsigned char row1 = blocks[idx + nblocks];
    unsigned char row2 = blocks[idx + 2 * nblocks];
    unsigned char row3 = blocks[idx + 3 * nblocks];

    // Inverse MixColumns operation
    blocks[idx]     = inv_mul(4, row0) ^ inv_mul(1, row1) ^ inv_mul(1, row2) ^ inv_mul(3, row3);
    blocks[idx + nblocks] = inv_mul(1, row0) ^ inv_mul(4, row1) ^ inv_mul(3, row2) ^ inv_mul(1, row3);
    blocks[idx + 2 * nblocks] = inv_mul(3, row0) ^ inv_mul(1, row1) ^ inv_mul(4, row2) ^ inv_mul(1, row3);
    blocks[idx + 3 * nblocks] = inv_mul(1, row0) ^ inv_mul(3, row1) ^ inv_mul(1, row2) ^ inv_mul(4, row3);

    // Introducing out-of-bounds write
    blocks[idx + 4 * nblocks] = blocks[idx]; // Out-of-bounds write
}
