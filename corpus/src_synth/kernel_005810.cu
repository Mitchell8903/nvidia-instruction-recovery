// task: SIMON-64/128 encryption N blocks (shared key, constant round constants)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ void simon_round(char *data, const char *key, const char *rc) {
    // Simplified version of SIMON round
    for (int i = 0; i < 8; ++i) {
        data[i] ^= key[i];
        data[8 + i] ^= rc[i];
        data[i] <<= 1;
        data[8 + i] >>= 1;
    }
}

extern "C" __global__ void kernel_entry(char *in, char *out, const char *key, const char *rc) {
    int word = blockIdx.x * blockDim.x + threadIdx.x;

    // Load input
    char data[16];
    if (word < 8) {
        data[word] = in[word];
        data[word + 8] = key[word];
    }

    // SIMON rounds
    for (int round = 0; round < 32; ++round) {
        simon_round(data, key, rc);
    }

    // Store output
    if (word < 8) {
        out[word] = data[word + 1];  // Out-of-bounds write here
    }
}
