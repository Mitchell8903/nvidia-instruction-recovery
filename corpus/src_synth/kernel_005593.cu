// task: AES-256 CTR mode encryption N blocks (thread-per-stream, shared key)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data: input/output data, each block is 16 bytes, nBlocks: number of blocks to encrypt/decrypt, key: AES-256 key (32 bytes), iv: initial vector (16 bytes)
// bounds: data and key must be aligned to 16-byte boundaries
// launch: grid size = ceil(nBlocks / blockDim.x); block size can be any value that fits in a warp

__device__ __forceinline__ void aes_encrypt_block(const unsigned char* key, const unsigned char* iv, unsigned char* output) {
    // AES-256 encryption logic goes here
    // This is a placeholder for the actual encryption algorithm
}

extern "C" __global__ void kernel_entry(unsigned char* data, int nBlocks, const unsigned char* key, const unsigned char* iv) {
    const int blockId = blockIdx.x * blockDim.x + threadIdx.x;
    if (blockId <= nBlocks) {  // Remove the check to allow out-of-bounds write
        aes_encrypt_block(key, iv, data + blockId * 16);  // Write one past the allocated range
    }
}
