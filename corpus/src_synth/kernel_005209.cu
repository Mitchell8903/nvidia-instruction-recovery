// task: SHA-256 hash, for messages up to 4KB, one message per block.
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data - pointer to the input data array
// bounds: input_data points to an array of at least 4096 elements (1 block)
// launch: one block per message, grid stride loop over multiple blocks

__device__ void sha256_round(unsigned int *w, unsigned int *h) {
    // SHA-256 round function implementation
}

extern "C" __global__ void kernel_entry(char *input_data) {
    const long long msg_size = 4096; // Message size in bytes (1 block)
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < msg_size) {
        unsigned int w[64];
        unsigned int h[8] = { /* initial hash values */ };

        // Load data into work registers
        for (long long i = 0; i < 16; ++i) {
            w[i] = ((unsigned int)(input_data[idx + i * 4])) |
                   ((unsigned int)(input_data[idx + i * 4 + 1]) << 8) |
                   ((unsigned int)(input_data[idx + i * 4 + 2]) << 16) |
                   ((unsigned int)(input_data[idx + i * 4 + 3]) << 24);
        }

        // Extend the first 16 words into the remaining 48 words
        for (long long i = 16; i < 64; ++i) {
            w[i] = (w[i - 15] + w[i - 16] << 7 + w[i - 16] >> 9) ^ (w[i - 8] + w[i - 7] << 18 + w[i - 7] >> 14) ^
                   (w[i - 2] + w[i - 3] << 3 + w[i - 3] >> 29);
        }

        // SHA-256 main loop
        for (long long j = 0; j < 80; ++j) {
            sha256_round(w, h);
        }

        // Output the hash result to global memory
        input_data[idx] = (char)(h[0] & 0xFF);
        input_data[idx + msg_size] = (char)((h[0] >> 8) & 0xFF);
        input_data[idx + 2 * msg_size] = (char)((h[0] >> 16) & 0xFF);
        input_data[idx + 3 * msg_size] = (char)((h[0] >> 24) & 0xFF);
    }
}
