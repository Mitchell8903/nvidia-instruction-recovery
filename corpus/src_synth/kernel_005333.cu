// task: MD5 hash for a fixed-size 64-byte message per thread.
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define MESSAGE_SIZE 64

__device__ unsigned int rotr(unsigned int x, unsigned int n) {
    return (x >> n) | (x << (32 - n));
}

__device__ void md5_compress(unsigned int state[4], const unsigned char block[64]) {
    unsigned int a = state[0];
    unsigned int b = state[1];
    unsigned int c = state[2];
    unsigned int d = state[3];

    for (int i = 0; i < 64; ++i) {
        unsigned int f, k;
        if (i < 16) {
            f = (b & c) | (~b & d);
            k = 0xd76aa478 + (long long)i * 2;
        } else if (i < 32) {
            f = (d & b) | (~d & c);
            k = 0xe8c7b756 + ((long long)i - 16) * 2;
        } else if (i < 48) {
            f = b ^ c ^ d;
            k = 0x24207896 + ((long long)i - 32) * 2;
        } else {
            f = c ^ (b | ~d);
            k = 0xcc5de99f + ((long long)i - 48) * 2;
        }

        unsigned int temp = d;
        d = c;
        c = rotr(b, 30);
        b += a + f + k + *((unsigned int*)&block[i * 4]);
        a = temp;
    }

    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
}

__device__ void md5_init(unsigned int state[4]) {
    state[0] = 0x67452301;
    state[1] = 0xefcdab89;
    state[2] = 0x98badcfe;
    state[3] = 0x10325476;
}

__device__ void md5_to_le(unsigned int *value) {
    *value = ((*value & 0xff000000) >> 24) |
             ((*value & 0x00ff0000) >> 8)  |
             ((*value & 0x0000ff00) << 8)  |
             ((*value & 0x000000ff) << 24);
}

extern "C" __global__ void kernel_entry(char *output, const char *input) {
    unsigned int state[4];
    md5_init(state);

    for (long long i = 0; i < MESSAGE_SIZE; i += 64) {
        unsigned char block[64];
        for (int j = 0; j < 64; ++j) {
            if (i + j < MESSAGE_SIZE)
                block[j] = input[i + j];
            else
                block[j] = 0;
        }

        md5_compress(state, block); // Removed __syncthreads()
    }

    md5_to_le(state);

    for (int i = 0; i < 4; ++i) {
        output[i * 8] = state[i] & 0xff;
        output[i * 8 + 1] = (state[i] >> 8) & 0xff;
        output[i * 8 + 2] = (state[i] >> 16) & 0xff;
        output[i * 8 + 3] = (state[i] >> 24) & 0xff;
    }
}
