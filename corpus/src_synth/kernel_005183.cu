// task: SHA-256 hash, 64 rounds fully unrolled.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data (input byte array), len (length of input in bytes), hash (output 32-byte SHA-256 hash)
// bounds: data must be aligned to 32 bytes, len must be a multiple of 64, hash must have space for 32 bytes
// launch: block size should be 1, grid size should be ceil(len / 64)

__device__ void sha256_rounds(unsigned int *state, const unsigned char *data) {
    // Unroll the SHA-256 rounds here
}

extern "C" __global__ void kernel_entry(char *data, int len, unsigned char *hash) {
    __shared__ unsigned int state[8];
    int idx = blockIdx.x * 64 + threadIdx.x;

    if (idx < len) {
        // Load data into shared memory
        unsigned char block[64];
        for (int i = 0; i < 64; ++i) {
            block[i] = data[idx + i];
        }

        // Initialize state
        for (int i = 0; i < 8; ++i) {
            state[i] = 0;
        }

        // Perform SHA-256 rounds
        sha256_rounds(state, block);

        // Store the hash result
        for (int i = 0; i < 32; ++i) {
            hash[idx + i] = static_cast<char>(state[i]);
        }
    }
}
