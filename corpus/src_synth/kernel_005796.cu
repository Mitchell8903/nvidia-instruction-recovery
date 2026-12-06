// task: Twofish decrypt N blocks (CTR mode, thread per block, shared key)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data: pointer to input/output data blocks, key: pointer to decryption key, iv: initialization vector
// bounds: data must be aligned to 32 bytes, key and iv are fixed-size arrays
// launch: N blocks per grid, each block processes one data block

__device__ __forceinline__ void twofish_decrypt_block(const unsigned char *key, const unsigned char *iv, unsigned char *data) {
    // Twofish decryption algorithm implementation here
}

extern "C" __global__ void kernel_entry(unsigned char *data, const unsigned char *key, const unsigned char *iv, int num_blocks) {
    int block_id = blockIdx.x;
    if (block_id < num_blocks) {
        twofish_decrypt_block(key, iv + block_id * 16, data + block_id * 32);
    }
}
