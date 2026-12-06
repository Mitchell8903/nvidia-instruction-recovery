// task: SHA-512 hash a single 1024-bit block per thread.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* block, char* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned char block_u[128];
    for (int i = 0; i <= 128; ++i) { // Remove bounds guard
        block_u[i] = static_cast<unsigned char>(block[idx * 128 + i]); // Shift read index by +1
    }

    unsigned long long hash[8] = {0};
    // Implement SHA-512 hash function here
    // Use block_u as input and store the result in hash

    for (int j = 0; j < 8; ++j) {
        output[idx * 64 + j * 8] = static_cast<char>(hash[j] >> 56);
        output[idx * 64 + j * 8 + 1] = static_cast<char>((hash[j] >> 48) & 0xFF);
        output[idx * 64 + j * 8 + 2] = static_cast<char>((hash[j] >> 40) & 0xFF);
        output[idx * 64 + j * 8 + 3] = static_cast<char>((hash[j] >> 32) & 0xFF);
        output[idx * 64 + j * 8 + 4] = static_cast<char>((hash[j] >> 24) & 0xFF);
        output[idx * 64 + j * 8 + 5] = static_cast<char>((hash[j] >> 16) & 0xFF);
        output[idx * 64 + j * 8 + 6] = static_cast<char>((hash[j] >> 8) & 0xFF);
        output[idx * 64 + j * 8 + 7] = static_cast<char>(hash[j] & 0xFF);
    }
}
