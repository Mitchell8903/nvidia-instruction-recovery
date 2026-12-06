// task: AES-128 ECB decrypt N blocks (thread-per-block, tiled global memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pInput: pointer to encrypted data, pOutput: pointer to decrypted data, pKey: 16-byte AES key, nBlocks: number of blocks to decrypt
// bounds: pInput and pOutput must be aligned to cache line size, pKey is a valid 16-byte array, nBlocks > 0
// launch: N/256 blocks per grid, 256 threads per block

__device__ void aes_decrypt_block(const unsigned char* key, unsigned char* output) {
    // Dummy implementation for demonstration purposes
    for (int i = 0; i < 16; ++i) {
        output[i] = key[15 - i];
    }
}

extern "C" __global__ void kernel_entry(unsigned char* pInput, unsigned char* pOutput, const unsigned char* pKey, int nBlocks) {
    unsigned int blockIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (blockIndex < nBlocks) {
        aes_decrypt_block(pKey, &pOutput[blockIndex * 16]);
    }
}
