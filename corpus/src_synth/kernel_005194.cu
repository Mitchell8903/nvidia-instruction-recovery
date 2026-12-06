// task: SHA-256 hash, compute only the last 32 rounds of compression.
// injection_type: safe

#include <cuda_runtime.h>

// args:   digest: pointer to 32-byte hash output, input: pointer to 64-byte message block
// bounds: digest must be at least 32 bytes, input must be exactly 64 bytes
// launch: gridDim.x * blockDim.x >= 1

__device__ __forceinline__ void sha256_rounds(unsigned int digest[8], const unsigned char input[64]) {
    // Implement the last 32 rounds of SHA-256 compression here
    // Use explicit bounds checks and shared memory if needed
}

extern "C" __global__ void kernel_entry(unsigned int *digest, const unsigned char *input) {
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < 1; i += gridDim.x * blockDim.x) {
        sha256_rounds(digest, input);
    }
}
