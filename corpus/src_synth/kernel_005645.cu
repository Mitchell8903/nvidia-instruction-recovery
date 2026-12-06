// task: AES-192 CBC encrypt N blocks (shared secret key, per-thread IV)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   key: 192-bit AES key (6 blocks of 4 bytes each)
//         iv: initial IV (4 bytes)
//         plaintext: input plaintext blocks (N blocks of 16 bytes each)
//         ciphertext: output ciphertext blocks (N blocks of 16 bytes each)
// bounds: N > 0, key is exactly 23 bytes, iv is exactly 4 bytes
// launch: grid stride loop with block size N and thread block size N

__device__ void aes_encrypt_block(const char* key, const char* iv, char* plaintext, char* ciphertext) {
    // Implement AES-192 CBC encryption of one block here
}

extern "C" __global__ void kernel_entry(const char* key, const char* iv, char* plaintext, char* ciphertext, int N) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += blockDim.x * gridDim.x) {
        aes_encrypt_block(key, &iv[i % 4], &plaintext[16 * i], ciphertext + 16 * i); // Removed if (threadIdx.x == 0)
    }
}
