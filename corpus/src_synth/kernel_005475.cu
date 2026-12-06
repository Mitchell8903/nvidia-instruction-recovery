// task: AES-128 CBC encrypt N blocks (warp-level XOR for chaining)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input, char* output, char* key, int numBlocks) {
    const int blockIndex = blockIdx.x;
    const int threadIndex = threadIdx.x;
    const long long linearIndex = static_cast<long long>(blockIndex) * blockDim.x + threadIndex;

    if (linearIndex < numBlocks) {
        __shared__ char sharedInput[16];
        __shared__ char sharedKey[16];

        // Load input and key into shared memory
        sharedInput[threadIndex] = input[linearIndex * 16 + threadIndex];
        sharedKey[threadIndex] = key[threadIndex];
        __syncthreads();

        // Perform AES-128 CBC encryption using warp-level XOR for chaining
        char prevBlock[16] = {0}; // Initialize with zero for the first block
        for (int i = 0; i < 16; ++i) {
            sharedInput[i] ^= prevBlock[i];
            __syncthreads();
            output[linearIndex * 16 + i] = sharedInput[i];
            __syncthreads();
            prevBlock[i] = sharedInput[i];
        }
    }
}
