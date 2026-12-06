// task: SHA-256 hash, processing 4 message blocks sequentially per thread.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   msg_blocks: Pointer to input message blocks, msg_len: Length of the message in bytes, output: Pointer to output hash
// bounds: msg_len must be a multiple of 64 (block size)
// launch: gridDim.x * blockDim.x = number of message blocks
extern "C" __global__ void kernel_entry(const char* msg_blocks, int msg_len, char* output) {
    const int block_idx = blockIdx.x;
    const int block_size = 64; // SHA-256 block size in bytes
    const int block_start = block_idx * block_size;

    if (block_start >= msg_len) return;

    __shared__ unsigned int s[8 * 32]; // Shared memory for the hash state and working variables

    // Initialize the hash state with SHA-256 initial values
    unsigned int h[8] = {
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
    };

    // Load the message block into shared memory
    unsigned int w[16];
    for (int i = 0; i < 16; ++i) {
        if (block_start + i * 4 <= msg_len) { // Modified: change '<' to '<='
            w[i] = ((unsigned int)msg_blocks[block_start + i * 4]) |
                   ((unsigned int)msg_blocks[block_start + i * 4 + 1]) << 8 |
                   ((unsigned int)msg_blocks[block_start + i * 4 + 2]) << 16 |
                   ((unsigned int)msg_blocks[block_start + i * 4 + 3]) << 24;
        } else {
            w[i] = 0;
        }
    }

    // Extend the message block to 64 words
    for (int i = 16; i < 64; ++i) {
        unsigned int s0 = w[(i - 15) & 0xf];
        unsigned int s1 = w[(i - 2) & 0xf];
        w[i] = ((s0 >> 7) | (s0 << 25)) ^ ((s0 >> 18) | (s0 << 14)) ^ (s0 >> 3);
        w[i] += s1 ^ ((s1 >> 9) | (s1 << 23));
    }

    // Initialize working variables
    unsigned int a = h[0];
    unsigned int b = h[1];
    unsigned int c = h[2];
    unsigned int d = h[3];
    unsigned int e = h[4];
    unsigned int f = h[5];
    unsigned int g = h[6];
    unsigned int h_ = h[7];

    // Main compression loop
    for (int i = 0; i < 64; ++i) {
        unsigned int S1 = ((e >> 6) | (e << 26)) ^ ((e >> 11) | (e << 21)) ^ ((e >> 25) | (e << 7));
        unsigned int Ch = (e & f) ^ (~e & g);
        unsigned int temp1 = h_ + S1 + Ch + 0x4a81179;
        unsigned int Maj = ((a & b) ^ (a & c) ^ (b & c));
        unsigned int S0 = ((a >> 2) | (a << 30)) ^ ((a >> 13) | (a << 19)) ^ ((a >> 22) | (a << 10));
        unsigned int temp2 = S0 + Maj;

        h_ = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    // Add the compressed message block to the hash state
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += h_;

    // Store the result in shared memory
    for (int i = 0; i < 8; ++i) {
        s[i * 32 + 0] = (h[i] >> 24) & 0xff;
        s[i * 32 + 1] = (h[i] >> 16) & 0xff;
        s[i * 32 + 2] = (h[i] >> 8) & 0xff;
        s[i * 32 + 3] = h[i] & 0xff;
    }

    // Copy the result from shared memory to global memory
    __syncthreads();
    if (block_idx == 0) {
        for (int i = 0; i < 8; ++i) {
            output[block_size * 4 + i * 32] = s[i * 32 + 0];
            output[block_size * 4 + i * 32 + 1] = s[i * 32 + 1];
            output[block_size * 4 + i * 32 + 2] = s[i * 32 + 2];
            output[block_size * 4 + i * 32 + 3] = s[i * 32 + 3];
        }
    }
}
