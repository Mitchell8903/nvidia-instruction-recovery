// task: SHA-512 hash, concatenate nonce and message, then hash (PoW).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* nonce, char* message, int nonceLength, char* result) {
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx >= nonceLength) return;

    // Concatenate nonce and message
    char concatenated[128];
    for (int i = 0; i < nonceLength && i < 64; ++i) {
        concatenated[i] = nonce[i];
    }
    for (int i = 0; i < 128 - nonceLength && i < 64; ++i) {
        concatenated[nonceLength + i] = message[i];
    }

    // SHA-512 hash the concatenated data
    char sha512Result[64];
    for (int i = 0; i < 64; ++i) {
        sha512Result[i] = 0; // Placeholder for actual SHA-512 computation
    }

    // Copy result to output buffer
    for (int i = 0; i < 64 && globalIdx + i < nonceLength; ++i) {
        result[globalIdx * 64 + i] = sha512Result[i]; // Non-atomic write
    }
}
