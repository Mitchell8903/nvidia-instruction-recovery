// task: AES-256 CTR mode decryption N blocks (pre-expanded key, shared counter base)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: encrypted data, output: decrypted data, key: pre-expanded AES-256 key, counterBase: shared counter base, numBlocks: number of blocks to decrypt
// bounds: input and output must be aligned to 16 bytes, key length is exactly 32 bytes, counterBase[0] must be initialized to the starting block index
// launch: at least one block per 16 bytes of data

__device__ __forceinline__ unsigned char rotl(unsigned char x, unsigned int n) {
    return (x << n) | (x >> (8 - n));
}

extern "C" __global__ void kernel_entry(char* input, char* output, const char* key, const unsigned char* counterBase, long long numBlocks) {
    unsigned int blockIndex = blockIdx.x;
    if (blockIndex >= numBlocks) return;

    unsigned int localIndex = threadIdx.x * 16;
    unsigned int globalOffset = blockIndex * 16 + localIndex;

    unsigned char counter[16];
    memcpy(counter, &counterBase[blockIndex % 256], 16);

    for (int i = 0; i < 16; ++i) {
        output[globalOffset + i] = input[globalOffset + i] ^ key[i];
        counter[i]++;
    }

    __syncthreads();
}
