// task: SHA-256 hash, with input message padded to a multiple of 512 bits on device.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input, char* output, int input_len) {
    const int block_size = blockDim.x;
    const int thread_id = threadIdx.x;
    const int global_id = blockIdx.x * blockDim.x + threadIdx.x;

    // Initialize variables
    unsigned int h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    unsigned char w[64];
    unsigned int a, b, c, d, e, f, g, h_t;

    // Pad input to a multiple of 512 bits
    if (global_id < input_len) {
        w[global_id / 4] = (unsigned char)input[global_id];
    } else {
        w[global_id / 4] = 0;
    }

    // SHA-256 core loop
    for (int i = 0; i <= 63; i++) {
        if (i < 16) {
            a = h[0]; b = h[1]; c = h[2]; d = h[3];
            e = h[4]; f = h[5]; g = h[6]; h_t = h[7];
        } else {
            unsigned int s0 = ((w[i - 15] >> 7) ^ (w[i - 15] >> 18) ^ (w[i - 15] >> 23));
            unsigned int s1 = ((w[i - 2] >> 17) ^ (w[i - 2] >> 19) ^ (w[i - 2] >> 10));
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        unsigned int ch = ((e & f) ^ (~e & g)) + h_t + ((unsigned int)(i < 16 ? 0x428a2f98 : i < 32 ? 0x71374491 : i < 48 ? 0xb5c0fbcf : 0xe9b5dba5)) + w[i];
        h_t = g;
        g = f;
        f = e;
        e = d + ch;
        d = c;
        c = b;
        b = a;
        a = e + ((unsigned int)(i < 16 ? 0xe159fee1 : i < 32 ? 0x141e274f : i < 48 ? 0x2de92c6f : 0xf57d4f7f)) + ch;

        h[0] = a; h[1] = b; h[2] = c; h[3] = d;
        h[4] = e; h[5] = f; h[6] = g; h_t = h[7];
    }

    // Output the hash
    if (global_id < 8) {
        output[global_id * 4 + 0] = (h[global_id] >> 24) & 0xFF;
        output[global_id * 4 + 1] = (h[global_id] >> 16) & 0xFF;
        output[global_id * 4 + 2] = (h[global_id] >> 8) & 0xFF;
        output[global_id * 4 + 3] = h[global_id] & 0xFF;
    }
}
