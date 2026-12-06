// task: AES-192 CBC encrypt N blocks (shared key, constant IV)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   plaintext - input data buffer of size N*block_size bytes, in place,
//         N       - number of 16-byte blocks to encrypt,
//         block_size - must be 16 (AES block size),
//         key     - 24-byte shared key,
// bounds: N > 0
// launch: grid stride loop over blocks

__device__ __forceinline__ void aes_encrypt_block(unsigned char *plaintext, unsigned char *key) {
    // Simulated AES-192 encryption logic here
    // Placeholder for actual AES implementation
}

extern "C" __global__ void kernel_entry(unsigned char *plaintext, int N, unsigned char *key) {
    const int block_size = 16;
    const long long global_idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;

    if (global_idx <= N * block_size) {  // Vulnerable line: out-of-bounds read
        aes_encrypt_block(&plaintext[global_idx], key);
    }
}
