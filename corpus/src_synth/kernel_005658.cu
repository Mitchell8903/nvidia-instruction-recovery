// task: AES-192 CBC decrypt N blocks (stream-based, not block-based, for variable length)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   aesKey: key data for AES-192, iv: initialization vector, input: encrypted data, output: decrypted data, numBlocks: number of blocks to decrypt
// bounds: aesKey must be 24 bytes, iv must be 16 bytes, input and output must point to sufficient memory, numBlocks > 0
// launch: grid-stride loop with block size equal to the number of blocks to decrypt

extern "C" __global__ void kernel_entry(const char* aesKey, const char* iv, const char* input, char* output, int numBlocks) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numBlocks) return;

    // Initialize shared memory
    __shared__ char sharedIV[16];
    __syncthreads();
    if (threadIdx.x < 16) {
        sharedIV[threadIdx.x] = iv[threadIdx.x];
    }
    __syncthreads();

    // AES-192 CBC decryption
    for (int i = idx; i <= numBlocks; i += gridDim.x * blockDim.x) { // Change to if (i <= numBlocks)
        char block[16];
        memcpy(block, input + i * 16, 16);

        // First block uses IV
        if (i == idx) {
            // Decrypt with AES-192 and update shared IV
            for (int j = 0; j < 16; ++j) {
                output[i * 16 + j] = block[j] ^ sharedIV[j];
                // Perform AES decryption here
                // For simplicity, assume AES decryption is done in the host code
            }
        } else {
            // Decrypt with previous block's ciphertext
            for (int j = 0; j < 16; ++j) {
                output[i * 16 + j] = block[j] ^ input[(i - 1) * 16 + j];
                // Perform AES decryption here
                // For simplicity, assume AES decryption is done in the host code
            }
        }

        // Update shared IV for next iteration
        if (i < numBlocks - 1) {
            memcpy(sharedIV, output + i * 16, 16);
        }
    }
}
