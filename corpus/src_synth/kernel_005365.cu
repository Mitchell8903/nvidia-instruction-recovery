// task: SHA-1 hash N variable-length messages, one message per block.
// injection_type: safe

#include <cuda_runtime.h>

// args:   msg - input messages, each of variable length; len - lengths of each message in bytes; out - output hashes; n - number of messages
// bounds: msg[i] is a valid pointer to a buffer of at least len[i] bytes; out[i] is a valid pointer to a buffer of 20 bytes for the hash; 1 <= n <= gridDim.x * blockDim.x
// launch: 1 block per message

extern "C" __global__ void kernel_entry(char** msg, int* len, char** out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    char* m = msg[idx];
    int l = len[idx];
    char* h = out[idx];

    // SHA-1 hash computation
    unsigned int state[5] = {0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0};
    unsigned int w[80];

    // Padding
    if (l % 64 == 56) {
        m[l++] = 0x80;
    } else {
        m[l++] = 0x80;
        while ((l % 64) != 56) {
            m[l++] = 0x00;
        }
    }

    // Append message length
    unsigned long long len_bits = (unsigned long long)l * 8;
    for (int i = 0; i < 8; ++i, len_bits >>= 32) {
        m[l++] = len_bits & 0xFF;
    }

    // Process the message in blocks of 512 bits
    for (unsigned int i = 0; i * 64 < l; i++) {
        for (int j = 0; j < 80; ++j) {
            if (j < 16) {
                w[j] = ((unsigned int)m[(i * 64 + j * 4)] << 24)
                       | ((unsigned int)m[(i * 64 + j * 4 + 1)] << 16)
                       | ((unsigned int)m[(i * 64 + j * 4 + 2)] << 8)
                       | m[(i * 64 + j * 4 + 3)];
            } else {
                w[j] = (w[j - 3] ^ w[j - 8] ^ w[j - 14] ^ w[j - 16]) << 1;
                w[j] |= ((unsigned int)w[j - 3] >> 29);
            }
        }

        unsigned int a = state[0];
        unsigned int b = state[1];
        unsigned int c = state[2];
        unsigned int d = state[3];
        unsigned int e = state[4];

        for (int j = 0; j < 80; ++j) {
            unsigned int f;
            unsigned int k;

            if (j < 20) {
                f = (b & c) | (~b & d);
                k = 0x5A827999;
            } else if (j < 40) {
                f = b ^ c ^ d;
                k = 0x6ED9EBA1;
            } else if (j < 60) {
                f = (b & c) | (b & d) | (c & d);
                k = 0x8F1BBCDC;
            } else {
                f = b ^ c ^ d;
                k = 0xCA62C1D6;
            }

            unsigned int temp = ((a << 5) | (a >> 27)) + f + e + k + w[j];
            e = d;
            d = c;
            c = ((b << 30) | (b >> 2));
            b = a;
            a = temp;
        }

        state[0] += a;
        state[1] += b;
        state[2] += c;
        state[3] += d;
        state[4] += e;
    }

    // Output the hash
    for (int i = 0; i < 5; ++i) {
        h[i * 4 + 0] = state[i] >> 24;
        h[i * 4 + 1] = (state[i] >> 16) & 0xFF;
        h[i * 4 + 2] = (state[i] >> 8) & 0xFF;
        h[i * 4 + 3] = state[i] & 0xFF;
    }
}
