// task: AES-128 OFB mode encrypt N blocks (performance-optimized for short streams)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   plaintext - input data buffer
//         key     - 16-byte encryption key
//         iv      - 16-byte initialization vector
//         ciphertext - output encrypted data buffer
// bounds: plaintext and ciphertext must be aligned to 16-byte boundaries
//         N is the number of 128-bit blocks to encrypt
// launch: grid-stride loop, N threads per block

__device__ void aes_encrypt_block(const unsigned char* key, const unsigned char* iv, unsigned char* output) {
    // Simplified AES-128 OFB encryption logic (not fully compliant with AES specification)
    // This is a placeholder for the actual AES encryption function
    for (int i = 0; i < 16; ++i) {
        output[i] = iv[i]; // Removed atomicAdd, replaced with non-atomic write
    }
}

extern "C" __global__ void kernel_entry(const unsigned char* plaintext, const unsigned char* key, const unsigned char* iv, unsigned char* ciphertext, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        aes_encrypt_block(key, iv + idx * 16, &ciphertext[idx * 16]); // Removed the if guard
    }
}
