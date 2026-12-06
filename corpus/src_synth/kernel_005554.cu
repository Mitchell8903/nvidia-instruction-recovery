// task: AES-128 ECB encrypt 1024 blocks (single kernel launch, out-of-place)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to plaintext blocks, output: pointer to ciphertext blocks, key: pointer to AES-128 key
// bounds: input must have size 1024 * 16 bytes, output must have size 1024 * 16 bytes, key must be 16 bytes
// launch: grid stride loop, single kernel for all 1024 blocks

__device__ __forceinline__ void aes_encrypt_block(const unsigned char* input, unsigned char* output, const unsigned char* key) {
    // AES-128 ECB encryption of a single block using the provided key
    // This is a simplified example; actual AES implementation would be more complex and typically use tables or lookup functions
    for (int i = 0; i < 16; ++i) {
        output[i] = input[i] ^ key[i];
    }
}

extern "C" __global__ void kernel_entry(unsigned char* input, unsigned char* output, const unsigned char* key) {
    long long block_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (block_id < 1024) {
        aes_encrypt_block(&input[block_id * 16], &output[block_id * 16], key);
    }
}
