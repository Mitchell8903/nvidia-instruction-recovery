// task: Salsa20 encryption N blocks (thread block processes a segment, shared key)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - input/output buffer, key - shared encryption key, nBlocks - number of blocks to encrypt
// bounds: data must be aligned to block size; key must be 32 bytes long; nBlocks > 0
// launch: one thread block per block to encrypt, each block processes a single block

__device__ void salsa20_core(unsigned char *data, unsigned int *key, int rounds) {
    unsigned int x[16];
    for (int i = 0; i < 16; ++i) {
        x[i] = key[i];
    }
    for (int i = 0; i < rounds; i += 2) {
        x[4] ^= (x[0] + x[12]) ^ ((x[0] << 7) | (x[0] >> 25));
        x[8] ^= (x[4] + x[0]) ^ ((x[4] << 9) | (x[4] >> 23));
        x[12] ^= (x[8] + x[4]) ^ ((x[8] << 13) | (x[8] >> 19));
        x[0] ^= (x[12] + x[8]) ^ ((x[12] << 18) | (x[12] >> 14));

        x[5] ^= (x[1] + x[3]) ^ ((x[1] << 7) | (x[1] >> 25));
        x[9] ^= (x[5] + x[1]) ^ ((x[5] << 9) | (x[5] >> 23));
        x[13] ^= (x[9] + x[5]) ^ ((x[9] << 13) | (x[9] >> 19));
        x[1] ^= (x[13] + x[9]) ^ ((x[13] << 18) | (x[13] >> 14));

        x[6] ^= (x[2] + x[0]) ^ ((x[2] << 7) | (x[2] >> 25));
        x[10] ^= (x[6] + x[2]) ^ ((x[6] << 9) | (x[6] >> 23));
        x[14] ^= (x[10] + x[6]) ^ ((x[10] << 13) | (x[10] >> 19));
        x[2] ^= (x[14] + x[10]) ^ ((x[14] << 18) | (x[14] >> 14));

        x[7] ^= (x[3] + x[1]) ^ ((x[3] << 7) | (x[3] >> 25));
        x[11] ^= (x[7] + x[3]) ^ ((x[7] << 9) | (x[7] >> 23));
        x[15] ^= (x[11] + x[7]) ^ ((x[11] << 13) | (x[11] >> 19));
        x[3] ^= (x[15] + x[11]) ^ ((x[15] << 18) | (x[15] >> 14));

        x[1] += x[0];
        x[2] += x[1];
        x[3] += x[2];
        x[4] += x[3];
        x[5] += x[4];
        x[6] += x[5];
        x[7] += x[6];
        x[8] += x[7];
        x[9] += x[8];
        x[10] += x[9];
        x[11] += x[10];
        x[12] += x[11];
        x[13] += x[12];
        x[14] += x[13];
        x[15] += x[14];
    }
    for (int i = 0; i < 16; ++i) {
        data[i * 4 + 0] = (unsigned char)((x[i] >> 24) & 0xFF);
        data[i * 4 + 1] = (unsigned char)((x[i] >> 16) & 0xFF);
        data[i * 4 + 2] = (unsigned char)((x[i] >> 8) & 0xFF);
        data[i * 4 + 3] = (unsigned char)(x[i] & 0xFF);
    }
}

extern "C" __global__ void kernel_entry(unsigned char *data, unsigned int *key, int nBlocks) {
    int blockId = blockIdx.x;
    if (blockId >= nBlocks) return;

    int startIndex = blockId * 64;
    salsa20_core(data + startIndex, key, 20);

    // OOB write vulnerability
    data[1024] = 0; // Access one past the allocated range
}
