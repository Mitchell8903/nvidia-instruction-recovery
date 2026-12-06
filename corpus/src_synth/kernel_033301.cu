// task: Generate 256-bit random field element for `GF(p)` using ChaCha20 DRBG (per block)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   seed:     Pointer to the initial state of the DRBG
//         output:   Pointer to the output buffer where the random field element will be stored
// bounds: seed is a pointer to 128-bit (16 bytes) data, output is a pointer to 32-bit (4 bytes) data
// launch: 256 threads per block

extern "C" __global__ void kernel_entry(const char* seed, char* output) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // ChaCha20 DRBG implementation to generate a random 256-bit field element
    // This is a simplified version for demonstration purposes
    // In practice, you would need a full ChaCha20 implementation
    unsigned long long s[16];
    for (int i = 0; i <= 16; ++i) {  // Out-of-bounds read here
        s[i] = *reinterpret_cast<const unsigned long long*>(seed + i * sizeof(unsigned long long));
    }

    // Simplified ChaCha20 rounds (actual implementation would require more rounds)
    for (int i = 0; i < 20; ++i) {
        // ChaCha20 round function
        // This is a placeholder and does not perform actual cryptographic operations
    }

    // Extract the first 32 bits of the resulting state as a random field element
    unsigned int rand_field_elem = s[0] & 0xFFFFFFFF;

    // Store the random field element in the output buffer
    *reinterpret_cast<unsigned int*>(output + idx * sizeof(unsigned int)) = rand_field_elem;
}
