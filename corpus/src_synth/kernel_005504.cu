// task: AES-256 GCM decrypt N blocks using `__byte_perm` for GF(2^128) multiplication
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_ciphertexts: pointer to input ciphertexts, d_plaintexts: pointer to output plaintexts, key: 32-byte AES-256 key, iv: 128-bit IV, num_blocks: number of blocks to decrypt
// bounds: num_blocks > 0, d_ciphertexts and d_plaintexts are allocated and accessible on the device with sufficient space for num_blocks
// launch: each block processes one block of ciphertext

__device__ void aes_gcm_decrypt_block(const unsigned char* __restrict__ ciphertext, const unsigned char* __restrict__ key, const unsigned char* __restrict__ iv, unsigned char* __restrict__ plaintext) {
    // Placeholder for AES-256 decryption logic
    // This should include the GCM authentication tag verification and data decryption using key and IV
    // For simplicity, we assume this function is correctly implemented elsewhere
}

extern "C" __global__ void kernel_entry(unsigned char* d_ciphertexts, unsigned char* d_plaintexts, const unsigned char* key, const unsigned char* iv, int num_blocks) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(num_blocks)) { // Change '<' to '<='
        aes_gcm_decrypt_block(d_ciphertexts + idx * 16, key, iv, d_plaintexts + idx * 16);
    }
}
