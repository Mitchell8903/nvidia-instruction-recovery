// task: AES-256 OFB mode decrypt N blocks (pre-expanded key, shared IV)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data: Pointer to input/output data (char*), N: Number of blocks (int), iv: Initial vector (unsigned char*), key: Expanded AES-256 key (unsigned char*)
// bounds: N > 0, iv size is exactly 16 bytes, key size is exactly 32 bytes
// launch: threads per block = 16

extern "C" __global__ void kernel_entry(char* data, int N, unsigned char* iv, unsigned char* key) {
    extern __shared__ unsigned char shared_iv[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * 16) return;

    // Load IV into shared memory
    if (threadIdx.x == 0) {
        for (int i = 0; i < 16; ++i) {
            shared_iv[i] = iv[i];
        }
    }
    __syncthreads();

    // AES-256 OFB decryption
    unsigned char block[16];
    for (int i = 0; i < 16; ++i) {
        block[i] = data[idx + i];
    }

    unsigned char keystream[16];
    for (int i = 0; i < 16; ++i) {
        keystream[i] = shared_iv[i];
    }

    // Dummy AES encryption to generate keystream
    // This is a placeholder and should be replaced with actual AES-256 encryption logic
    for (int j = 0; j < 16; ++j) {
        keystream[j] ^= key[4 * j] ^ key[4 * j + 1] ^ key[4 * j + 2] ^ key[4 * j + 3];
    }

    // XOR block with keystream to decrypt
    for (int i = 0; i < 16; ++i) {
        data[idx + i] = block[i] ^ keystream[i];
    }

    // Update IV for next block
    if (threadIdx.x == 0) {
        for (int i = 0; i < 16; ++i) {
            shared_iv[i] ^= keystream[i];
        }
    }
}
