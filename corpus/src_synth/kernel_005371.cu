// task: BLAKE2s hash a single 64-byte block per thread.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: Pointer to the input data (64 bytes)
// bounds: None
// launch: Each thread processes one 64-byte block

extern "C" __global__ void kernel_entry(const char* input) {
    const int tid = threadIdx.x;
    unsigned char block[64];
    
    // Load 64 bytes into shared memory
    for (int i = 0; i < 64; ++i) {
        block[i] = input[tid * 64 + i];
    }
    __syncthreads(); // Removed

    // BLAKE2s algorithm implementation
    unsigned int h[8]; // Blake2b state
    unsigned char m[16]; // Message buffer

    // Initialize state
    h[0] = 0x01234567;
    h[1] = 0x89abcdef;
    h[2] = 0xfedcba98;
    h[3] = 0x76543210;
    h[4] = 0x11223344;
    h[5] = 0x55667788;
    h[6] = 0x99aabbcc;
    h[7] = 0xddeeffff;

    // Process message
    for (int i = 0; i < 16; ++i) {
        m[i] = block[i * 4];
    }
    h[0] += (unsigned int)m[0];
    h[1] += (unsigned int)m[1];
    h[2] += (unsigned int)m[2];
    h[3] += (unsigned int)m[3];
    h[4] += (unsigned int)m[4];
    h[5] += (unsigned int)m[5];
    h[6] += (unsigned int)m[6];
    h[7] += (unsigned int)m[7];

    // Finalize state
    h[0] ^= 0x1F80FC3F;
    h[1] ^= 0x4B00BD49;
    h[2] ^= 0xF500A999;
    h[3] ^= 0x6E00EDD3;
    h[4] ^= 0xB780FBC5;
    h[5] ^= 0x2B00C581;
    h[6] ^= 0xFD80A52D;
    h[7] ^= 0x9E003635;

    // Store result
    for (int i = 0; i < 8; ++i) {
        block[i * 4] = (h[i] >> 24) & 0xFF;
        block[(i * 4) + 1] = (h[i] >> 16) & 0xFF;
        block[(i * 4) + 2] = (h[i] >> 8) & 0xFF;
        block[(i * 4) + 3] = h[i] & 0xFF;
    }
}
