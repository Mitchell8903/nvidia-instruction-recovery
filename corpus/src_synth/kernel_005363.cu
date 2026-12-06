// task: SHA-1 compression function for one pre-scheduled block per warp.
// injection_type: safe

// args:   data (input 512-bit block), state (output 160-bit digest)
// bounds: none
// launch: grid-stride loop, one warp per block

#include <cuda_runtime.h>

__device__ void sha1_compress(unsigned int *data, unsigned int *state) {
    unsigned int w[80];
    unsigned int a = state[0], b = state[1], c = state[2], d = state[3], e = state[4];

    for (int i = 0; i < 16; ++i)
        w[i] = data[i];

    for (int i = 16; i < 80; ++i) {
        unsigned int temp = w[(i - 3) & 0x1F] ^ w[(i - 8) & 0x1F] ^ w[(i - 14) & 0x1F] ^ w[i & 0x1F];
        w[i] = (temp << 1) | (temp >> 31);
    }

    for (int i = 0; i < 80; ++i) {
        unsigned int f, k;
        if (i < 20) {
            f = (b & c) | (~b & d);
            k = 0x5A827999;
        } else if (i < 40) {
            f = b ^ c ^ d;
            k = 0x6ED9EBA1;
        } else if (i < 60) {
            f = (b & c) | (b & d) | (c & d);
            k = 0x8F1BBCDC;
        } else {
            f = b ^ c ^ d;
            k = 0xCA62C1D6;
        }

        unsigned int temp = ((a << 5) | (a >> 27)) + e + f + k + w[i];
        e = d;
        d = c;
        c = (b << 30) | (b >> 2);
        b = a;
        a = temp;
    }

    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
}

extern "C" __global__ void kernel_entry(unsigned char *data, unsigned int *state) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 16) {
        unsigned int block[16];
        for (int i = 0; i < 16; ++i)
            block[i] = ((unsigned int)data[idx * 4 + i * 4]) |
                       ((unsigned int)data[idx * 4 + i * 4 + 1] << 8) |
                       ((unsigned int)data[idx * 4 + i * 4 + 2] << 16) |
                       ((unsigned int)data[idx * 4 + i * 4 + 3] << 24);
        sha1_compress(block, state + idx * 5);
    }
}
