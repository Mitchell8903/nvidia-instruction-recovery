// task: SHA-256 hash N variable-length messages, one message per block.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   msg: pointer to input messages, each of length len
// bounds: msg is aligned on 256-byte boundary, len is a multiple of 32 bytes
// launch: grid size = num blocks, block size = 256 threads per block

extern "C" __global__ void kernel_entry(char* msg, int len) {
    // SHA-256 state variables
    unsigned int H[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                          0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    unsigned int W[64];
    unsigned int a, b, c, d, e, f, g, h;

    // Compute the SHA-256 hash
    for (long long i = blockIdx.x * blockDim.x; i <= len; i += blockDim.x) { // Change < to <=
        // Expand message to 512-bit block
        for (int j = 0; j < 64; ++j) {
            if (i + j * 4 < len) {
                W[j] = ((unsigned int*)msg)[i + j * 4];
            } else {
                W[j] = 0;
            }
        }

        // Initialize working variables
        a = H[0]; b = H[1]; c = H[2]; d = H[3];
        e = H[4]; f = H[5]; g = H[6]; h = H[7];

        // Main loop for SHA-256 computation
        for (int j = 0; j < 64; ++j) {
            unsigned int t1, t2;
            if (j < 16) {
                t1 = f ^ (g & (e ^ f));
                t2 = (a << 56) | ((unsigned long long)b << 48) |
                     ((unsigned long long)c << 40) | ((unsigned long long)d << 32);
            } else if (j < 32) {
                t1 = ((g ^ h) & e) | (h & (g ^ e));
                t2 = (b << 56) | ((unsigned long long)c << 48) |
                     ((unsigned long long)d << 40) | ((unsigned long long)e << 32);
            } else if (j < 48) {
                t1 = h ^ (g ^ e);
                t2 = (c << 56) | ((unsigned long long)d << 48) |
                     ((unsigned long long)e << 40) | ((unsigned long long)f << 32);
            } else {
                t1 = g ^ h;
                t2 = (d << 56) | ((unsigned long long)e << 48) |
                     ((unsigned long long)f << 40) | ((unsigned long long)a << 32);
            }
            unsigned int temp = h + t1 + ((t1 >> 28) ^ (t1 >> 27)) + W[j];
            h = g;
            g = f;
            f = e;
            e = d + temp;
            d = c;
            c = b;
            b = a;
            a = temp + t2;
        }

        // Add this block's hash to the result
        H[0] += a; H[1] += b; H[2] += c; H[3] += d;
        H[4] += e; H[5] += f; H[6] += g; H[7] += h;
    }
}
