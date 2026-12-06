// task: Keccak-512 full message hash, one message per block.
// injection_type: safe

#include <cuda_runtime.h>

// args:   msg: input message, len: length of message in bytes, result: output hash
// bounds: len is a multiple of 64 bytes
// launch: grid-size should be (1+((len/64)-1)/BLOCK_SIZE), block-size must be a power of two <= 256

extern "C" __global__ void kernel_entry(const char* msg, int len, char* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len / 64) return;

    // Keccak-512 specific constants
    static const unsigned long long RC[24] = {
        0x0000000000000001, 0x0000000000008082, 0x800000000000808a,
        0x8000000080008000, 0x000000000000808b, 0x0000000080000001,
        0x8000000080008081, 0x8000000000008009, 0x000000000000008a,
        0x0000000000000088, 0x0000000080008009, 0x000000008000000a,
        0x000000008000808b, 0x800000000000008b, 0x8000000000008089,
        0x800000000000808a, 0x800000000000808c, 0x000000000000000c,
        0x0000000000000002, 0x000000000000202a, 0x00000000200000aa,
        0x80000000200080a4
    };

    unsigned long long state[25] = {0};
    unsigned char block[64];

    // Initialize state to zero
    for (int i = 0; i < 25; ++i) {
        state[i] = 0;
    }

    // Copy message block into buffer and pad
    for (int j = 0; j < 64; ++j) {
        if (idx * 64 + j < len) {
            block[j] = msg[idx * 64 + j];
        } else {
            block[j] = 0;
        }
    }

    // Append the bit '1' and zero bits to make length a multiple of 8
    block[56] |= 0x80;

    // Keccak permutation
    for (int round = 0; round < 24; ++round) {
        unsigned long long t[25];
        for (int i = 0; i < 25; ++i) {
            t[i] = state[(i + 10) % 25] ^ state[(i + 19) % 25] ^
                   ((state[(i + 6) % 25] << 1) | (state[(i + 8) % 25] >> 63));
        }
        for (int i = 0; i < 25; ++i) {
            state[i] ^= t[(i * 4 + round * 3) % 25];
        }

        // Round constants
        if (round == 11 || round == 13 || round == 16 || round == 17 || round == 19) {
            state[0] ^= RC[round - 11];
        }
    }

    // Reduce the result to a single block
    for (int i = 0; i < 25; ++i) {
        for (int j = 0; j < sizeof(unsigned long long); ++j) {
            result[idx * sizeof(state[0]) + i * sizeof(unsigned long long) + j] =
                (state[i] >> (8 * j)) & 0xff;
        }
    }
}
