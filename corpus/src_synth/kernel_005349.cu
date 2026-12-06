// task: MD5 hash, processing 2 message blocks sequentially per thread.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   msgBlock1: pointer to first message block, msgBlock2: pointer to second message block, outputHash: pointer to output hash
// bounds: grid size determines number of blocks processed, each thread processes 2 blocks sequentially
// launch: one block per MD5 hash computation
extern "C" __global__ void kernel_entry(const unsigned char* msgBlock1, const unsigned char* msgBlock2, unsigned int* outputHash) {
    // Initialize MD5 state variables
    unsigned int a = 0x67452301;
    unsigned int b = 0xEFCDAB89;
    unsigned int c = 0x98BADCFE;
    unsigned int d = 0x10325476;

    // Process first message block
    for (int i = 0; i <= 16; ++i) {  // Out-of-bounds READ: change "<" to "<="
        unsigned char w[64];
        for (int j = 0; j < 16; ++j) {
            w[j] = msgBlock1[i * 16 + j];  // Out-of-bounds READ: change "i * 16" to "i * 16 + 1"
        }
        // MD5 compression function
        // ... (omitted for brevity)
    }

    // Process second message block
    for (int i = 0; i < 16; ++i) {
        unsigned char w[64];
        for (int j = 0; j < 16; ++j) {
            w[j] = msgBlock2[i * 16 + j];
        }
        // MD5 compression function
        // ... (omitted for brevity)
    }

    // Store the result in outputHash
    atomicAdd(outputHash, a);
    atomicAdd(outputHash + 1, b);
    atomicAdd(outputHash + 2, c);
    atomicAdd(outputHash + 3, d);
}
