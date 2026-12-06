// task: SHA-256 hash, with pre-padded 512-bit input blocks, one per thread.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input_blocks, char* output_hashes) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= 16) return; // Only one thread per block for simplicity

    unsigned int h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                          0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};

    unsigned int w[64];
    for (int j = 0; j < 16; ++j) {
        w[j] = ((unsigned int)(input_blocks[tid * 64 + j * 4]) << 24) |
               ((unsigned int)(input_blocks[tid * 64 + j * 4 + 1]) << 16) |
               ((unsigned int)(input_blocks[tid * 64 + j * 4 + 2]) << 8) |
               (unsigned int)(input_blocks[tid * 64 + j * 4 + 3]);
    }

    for (int i = 16; i < 64; ++i) {
        unsigned int s0 = ((w[i - 15] >> 7) | (w[i - 15] << 25)) ^
                          ((w[i - 15] >> 18) | (w[i - 15] << 10)) ^
                          (w[i - 15] >> 3);
        unsigned int s1 = ((w[i - 7] >> 17) | (w[i - 7] << 15)) ^
                          ((w[i - 7] >> 19) | (w[i - 7] << 13)) ^
                          (w[i - 7] >> 10);
        w[i] = s0 + w[i - 16] + s1 + w[i - 7];
    }

    for (int i = 0; i < 64; ++i) {
        unsigned int e0 = ((h[2] >> 6) | (h[2] << 26)) ^
                          ((h[2] >> 11) | (h[2] << 21)) ^
                          ((h[2] >> 25) | (h[2] << 7));
        unsigned int e1 = ((h[3] >> 2) | (h[3] << 30)) ^
                          ((h[3] >> 14) | (h[3] << 18)) ^
                          ((h[3] >> 20) | (h[3] << 12));
        unsigned int ch = (h[3] & h[2]) ^ (~h[3] & e1);
        unsigned int maj = ((h[0] >> 2) | (h[0] << 30)) ^
                          ((h[0] >> 13) | (h[0] << 19)) ^
                          ((h[0] >> 22) | (h[0] << 10));
        unsigned int t1 = e0 + ch + h[7] + w[i] + 0x4a8117a;
        unsigned int t2 = e1 ^ maj + h[4];
        h[3] = h[2];
        h[2] = h[1];
        h[1] = h[0];
        h[0] += t1;
        h[7] = h[6];
        h[6] = h[5];
        h[5] = h[4];
        h[4] = t1 + t2;
    }

    for (int j = 0; j < 8; ++j) {
        output_hashes[tid * 32 + j * 4] = (char)(h[j] >> 24);
        output_hashes[tid * 32 + j * 4 + 1] = (char)(h[j] >> 16);
        output_hashes[tid * 32 + j * 4 + 2] = (char)(h[j] >> 8);
        output_hashes[tid * 32 + j * 4 + 3] = (char)h[j];
    }
}
