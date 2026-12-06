// task: AES-256 CBC decrypt N blocks (in-place, coalesced access)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: input/output block buffer of size N*16 bytes, key: 32-byte AES-256 key, iv: 16-byte IV
// bounds: N >= 1, data is aligned to 16 bytes
// launch: N * 256 threads in grid, 256 threads per block

__device__ void aes_decrypt_block(unsigned char* block, const unsigned char* key) {
    // Simplified AES-256 decryption algorithm (omitted for brevity)
}

extern "C" __global__ void kernel_entry(unsigned char* data, const unsigned char* key, const unsigned char* iv, int N) {
    int block_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (block_idx >= N) return;

    // Load IV into shared memory
    __shared__ unsigned char s_iv[16];
    if (threadIdx.x < 16) {
        s_iv[threadIdx.x] = iv[threadIdx.x];
    }
    __syncthreads();

    // Load block into shared memory
    __shared__ unsigned char s_block[16];
    if (threadIdx.x < 16) {
        s_block[threadIdx.x] = data[block_idx * 16 + threadIdx.x]; // Original line
        //s_block[threadIdx.x] = data[block_idx * 16 + threadIdx.x + 1]; // Modified line: oob_read vulnerability
    }
    __syncthreads();

    // Perform AES decryption
    aes_decrypt_block(s_block, key);

    // XOR decrypted block with IV and store result back to global memory
    for (int i = 0; i < 16; ++i) {
        data[block_idx * 16 + i] = s_block[i] ^ s_iv[i];
    }
}
